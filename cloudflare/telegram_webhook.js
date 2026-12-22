/**
 * Autonomous Newsroom — $0/month Cloudflare Worker Telegram Webhook, Cron & Workers AI Image Gen
 *
 * 1. Receives Telegram inline button callbacks and editor commands 24/7 (100k req/day free,
 *    zero credit card), validates secret header + authorized chat_id, acknowledges button taps
 *    in <100ms, and dispatches GitHub Actions `repository_dispatch` (`telegram_editor_action`).
 * 2. Fires exact-to-the-second Cloudflare Cron Triggers (free tier includes up to 5 crons)
 *    and dispatches `repository_dispatch` (`scheduled_newsroom_slot`) to GitHub Actions,
 *    eliminating GitHub Actions native `on: schedule` delays and dropped runs.
 * 3. Serves authenticated `POST /generate-image` powered by Cloudflare Workers AI Free Tier
 *    (`@cf/black-forest-labs/flux-1-schnell`, 10,000 free Neurons/day = ~60-90 bespoke AI news
 *    photographs per day at $0/month) when the `AI` binding is enabled on the Worker.
 *
 * Required Cloudflare Worker Secrets / Environment Variables:
 *   - TELEGRAM_BOT_TOKEN       : Bot token from @BotFather
 *   - TELEGRAM_EDITOR_CHAT_ID  : Numeric Telegram chat ID of the authorized editor
 *   - TELEGRAM_WEBHOOK_SECRET  : Random secret passed to Telegram `setWebhook` secret_token
 *   - GITHUB_PAT               : Fine-grained GitHub token (Contents: Read & Write)
 *   - GITHUB_REPO              : e.g. "beratyukselen/autonomous-newsroom"
 * Optional Bindings / Secrets for $0 Bespoke AI News Photos:
 *   - AI (Workers AI binding)  : Settings -> Bindings -> Add -> Workers AI -> Variable name: `AI`
 *   - IMAGE_GEN_SECRET         : Optional override auth secret (defaults to SHA-256 derived from
 *                                `TELEGRAM_BOT_TOKEN`, so zero extra secrets are required!)
 *
 * Cloudflare Cron Triggers (UTC -> Istanbul = UTC+3):
 *   - "45 4 * * *"             -> 07:45 Istanbul (morning-brief: Gaziantep weather+FX+fuel Story)
 *   - "0 5 * * *"              -> 08:00 Istanbul (outages: GASKİ water outage auto-publish)
 *   - "30 5,9,12,15,17,19 * * *" -> 08:30, 12:30, 15:30, 18:30, 20:30, 22:30 Istanbul (news-slot)
 *   - "30 14 * * *"              -> 17:30 Istanbul (pharmacy: Şahinbey on-duty pharmacies Story)
 */

const ACK_LABELS = {
  publish: "🚀 Instagram'da yayınlanıyor (~20 sn)...",
  publish_story: "📲 Gönderi + Hikaye yayınlanıyor (~30 sn)...",
  regen: "🎨 Habere özel yeni AI görsel üretiliyor (~20 sn)...",
  queue: "⏰ Sıraya ekleniyor...",
  edit: "✏️ Yeni açıklamayı metin olarak gönderin.",
  reject: "❌ Reddediliyor...",
};

const CRON_TASK_MAP = {
  "45 4 * * *": "morning-brief",
  "0 5 * * *": "outages",
  "30 14 * * *": "pharmacy",
  "30 5,9,12,15,17 * * *": "news-slot",
  "30 5,9,12,15,17,19 * * *": "news-slot",
};

function toBase64Utf8(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const b of bytes) {
    binary += String.fromCharCode(b);
  }
  return btoa(binary);
}

async function sha256Hex(input) {
  const data = new TextEncoder().encode(input);
  const digest = await crypto.subtle.digest("SHA-256", data);
  return Array.from(new Uint8Array(digest))
    .map((b) => b.toString(16).padStart(2, "0"))
    .join("");
}

function timingSafeEqual(a, b) {
  if (!a || !b || a.length !== b.length) return false;
  let diff = 0;
  for (let i = 0; i < a.length; i += 1) {
    diff |= a.charCodeAt(i) ^ b.charCodeAt(i);
  }
  return diff === 0;
}

async function expectedImageAuthToken(env) {
  if (env.IMAGE_GEN_SECRET && String(env.IMAGE_GEN_SECRET).trim()) {
    return String(env.IMAGE_GEN_SECRET).trim();
  }
  if (env.TELEGRAM_BOT_TOKEN && String(env.TELEGRAM_BOT_TOKEN).trim()) {
    return sha256Hex(`newsroom-ai-image:${String(env.TELEGRAM_BOT_TOKEN).trim()}`);
  }
  return "";
}

async function handleGenerateImage(request, env) {
  const expected = await expectedImageAuthToken(env);
  const provided = String(request.headers.get("X-Newsroom-Auth") || "").trim();
  if (!expected || !timingSafeEqual(provided, expected)) {
    return Response.json({ error: "Unauthorized" }, { status: 401 });
  }
  if (!env.AI) {
    return Response.json(
      { error: "Cloudflare Workers AI binding (AI) is not configured" },
      { status: 503 },
    );
  }

  let body;
  try {
    body = await request.json();
  } catch {
    return Response.json({ error: "Invalid JSON body" }, { status: 400 });
  }

  const prompt = String(body?.prompt || "").trim().slice(0, 1000);
  if (!prompt) {
    return Response.json({ error: "Missing prompt" }, { status: 400 });
  }

  const rawSteps = Number(body?.steps ?? 4);
  const steps = Number.isFinite(rawSteps) ? Math.min(8, Math.max(2, Math.round(rawSteps))) : 4;
  // `@cf/black-forest-labs/flux-1-schnell` only accepts `{ prompt, steps }` (rejects extra keys)
  const aiInput = { prompt, steps };

  try {
    const result = await env.AI.run("@cf/black-forest-labs/flux-1-schnell", aiInput);
    if (!result || !result.image) {
      return Response.json({ error: "Empty image response from FLUX" }, { status: 502 });
    }
    const binary = atob(result.image);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i);
    }
    return new Response(bytes, {
      status: 200,
      headers: {
        "Content-Type": "image/jpeg",
        "Cache-Control": "no-store",
      },
    });
  } catch (err) {
    return Response.json(
      { error: `Workers AI FLUX failed: ${String(err?.message || err).slice(0, 200)}` },
      { status: 502 },
    );
  }
}

async function answerCallback(botToken, callbackQueryId, text) {
  await fetch(`https://api.telegram.org/bot${botToken}/answerCallbackQuery`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      callback_query_id: callbackQueryId,
      text,
    }),
  });
}

async function sendTelegramMessage(botToken, chatId, text) {
  if (!botToken || !chatId) return;
  await fetch(`https://api.telegram.org/bot${botToken}/sendMessage`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chat_id: chatId,
      text,
    }),
  });
}

async function dispatchGitHubEvent(env, eventType, payload) {
  const resp = await fetch(
    `https://api.github.com/repos/${env.GITHUB_REPO}/dispatches`,
    {
      method: "POST",
      headers: {
        Authorization: `Bearer ${env.GITHUB_PAT}`,
        Accept: "application/vnd.github+json",
        "User-Agent": "autonomous-newsroom-webhook",
        "Content-Type": "application/json",
      },
      body: JSON.stringify({
        event_type: eventType,
        client_payload: payload,
      }),
    },
  );
  if (!resp.ok) {
    const errBody = await resp.text();
    throw new Error(
      `GitHub dispatch (${eventType}) failed (${resp.status}): ${errBody.slice(0, 200)}`,
    );
  }
}

export default {
  async scheduled(controller, env, ctx) {
    const cronExpr = String(controller.cron || "").trim();
    const task = CRON_TASK_MAP[cronExpr] || "news-slot";
    console.log(`Cloudflare Cron fired: cron="${cronExpr}" -> task="${task}"`);
    ctx.waitUntil(
      dispatchGitHubEvent(env, "scheduled_newsroom_slot", {
        task,
        cron: cronExpr,
        triggered_at: new Date().toISOString(),
      }),
    );
  },

  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    if (request.method === "GET") {
      const aiReady = Boolean(env.AI);
      return new Response(
        `Autonomous Newsroom Telegram Webhook, Cron & AI Image OK (ai_ready=${aiReady})`,
        { status: 200 },
      );
    }
    if (request.method === "POST" && url.pathname === "/generate-image") {
      return handleGenerateImage(request, env);
    }
    if (request.method !== "POST") {
      return new Response("Method Not Allowed", { status: 405 });
    }

    // 1. Validate Telegram webhook secret header to block forged HTTP calls
    if (env.TELEGRAM_WEBHOOK_SECRET) {
      const provided = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (provided !== env.TELEGRAM_WEBHOOK_SECRET) {
        return new Response("Unauthorized", { status: 401 });
      }
    }

    let update;
    try {
      update = await request.json();
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    const authorizedChat = String(env.TELEGRAM_EDITOR_CHAT_ID || "").trim();

    // 2. Handle Inline Keyboard Button Callbacks (`ed:<action>:<post_hex>`)
    if (update.callback_query) {
      const cb = update.callback_query;
      const chatId = String(cb.message?.chat?.id ?? "").trim();
      if (!authorizedChat || chatId !== authorizedChat) {
        await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, "Yetkisiz erişim.");
        return new Response("OK", { status: 200 });
      }

      const data = String(cb.data || "");
      const parts = data.split(":");
      if (parts.length === 3 && parts[0] === "ed") {
        const action = parts[1];
        const postId = parts[2];
        const ackText = ACK_LABELS[action] || "⏳ İşleniyor...";
        await answerCallback(env.TELEGRAM_BOT_TOKEN, cb.id, ackText);
        ctx.waitUntil(
          dispatchGitHubEvent(env, "telegram_editor_action", {
            action,
            post_id: postId,
            text_b64: "",
          }),
        );
      }
      return new Response("OK", { status: 200 });
    }

    // 3. Handle Text Commands (`/start`, `/status`, `/haber`, `/quiz`, `/gunaydin`, `/cancel`, `/id`) and Caption Edits
    if (update.message && typeof update.message.text === "string") {
      const chatId = String(update.message.chat?.id ?? "").trim();
      const senderId = String(update.message.from?.id ?? "").trim();
      const chatType = String(update.message.chat?.type ?? "private");
      const isGroupChat = chatType === "group" || chatType === "supergroup";
      const text = update.message.text.trim();
      const cmd = text.split(/\s+/)[0].split("@")[0].toLowerCase();

      // Safe helper so the authorized owner can fetch a new private group's chat ID via `/id`
      if (
        cmd === "/id" &&
        authorizedChat &&
        (chatId === authorizedChat || senderId === authorizedChat)
      ) {
        ctx.waitUntil(
          sendTelegramMessage(
            env.TELEGRAM_BOT_TOKEN,
            chatId,
            `🆔 Bu sohbetin Chat ID'si:\n${chatId}\n\n(Gönderen Kullanıcı ID: ${senderId})`,
          ),
        );
        return new Response("OK", { status: 200 });
      }

      if (!authorizedChat || chatId !== authorizedChat) {
        return new Response("OK", { status: 200 });
      }

      if (cmd === "/gunaydin" || cmd === "/sabah") {
        ctx.waitUntil(
          dispatchGitHubEvent(env, "scheduled_newsroom_slot", {
            task: "morning-brief",
            cron: "telegram_manual",
            triggered_at: new Date().toISOString(),
          }),
        );
        ctx.waitUntil(
          sendTelegramMessage(
            env.TELEGRAM_BOT_TOKEN,
            authorizedChat,
            "☀️ Gaziantep Günaydın sabah hikayesi hazırlanıp yayınlanıyor (~25 sn)...",
          ),
        );
        return new Response("OK", { status: 200 });
      }

      if (cmd === "/quiz" || cmd === "/yarisma") {
        const topicArg = text.split(/\s+/).slice(1).join(" ").trim().slice(0, 40);
        ctx.waitUntil(
          dispatchGitHubEvent(env, "scheduled_newsroom_slot", {
            task: "quiz-reel",
            topic: topicArg,
            cron: "telegram_manual",
            triggered_at: new Date().toISOString(),
          }),
        );
        const topicSuffix = topicArg ? ` (Konu: ${topicArg})` : "";
        ctx.waitUntil(
          sendTelegramMessage(
            env.TELEGRAM_BOT_TOKEN,
            authorizedChat,
            `🎬 10 Soruluk Gaziantep Quiz Reels videosu hazırlanıyor${topicSuffix} (~45 sn içinde önizleme gelecek)...`,
          ),
        );
        return new Response("OK", { status: 200 });
      }

      if (cmd === "/haber" || cmd === "/tara") {
        ctx.waitUntil(
          dispatchGitHubEvent(env, "scheduled_newsroom_slot", {
            task: "news-slot",
            cron: "telegram_manual",
            triggered_at: new Date().toISOString(),
          }),
        );
        ctx.waitUntil(
          sendTelegramMessage(
            env.TELEGRAM_BOT_TOKEN,
            authorizedChat,
            "🕷️ Şahinbey 16 kaynaktan taranıyor (~45 sn içinde en iyi haber kartı gelecek)...",
          ),
        );
        return new Response("OK", { status: 200 });
      }

      let payload = null;
      if (cmd === "/start" || cmd === "/status") {
        payload = { action: "status", post_id: "", text_b64: "" };
      } else if (cmd === "/cancel") {
        payload = { action: "cancel", post_id: "", text_b64: "" };
      } else if (!text.startsWith("/")) {
        // In group chats, only forward direct replies to the bot as caption edits so co-editors
        // can chat freely with each other without triggering GitHub Actions runs.
        const isReplyToBot = Boolean(update.message.reply_to_message?.from?.is_bot);
        if (!isGroupChat || isReplyToBot) {
          payload = {
            action: "text_reply",
            post_id: "",
            text_b64: toBase64Utf8(text),
          };
        }
      }

      if (payload) {
        ctx.waitUntil(dispatchGitHubEvent(env, "telegram_editor_action", payload));
      }
    }

    return new Response("OK", { status: 200 });
  },
};
