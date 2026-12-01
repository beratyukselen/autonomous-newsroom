/**
 * Autonomous Newsroom — $0/month Cloudflare Worker Telegram Webhook & Cron Scheduler
 *
 * 1. Receives Telegram inline button callbacks and editor commands 24/7 (100k req/day free,
 *    zero credit card), validates secret header + authorized chat_id, acknowledges button taps
 *    in <100ms, and dispatches GitHub Actions `repository_dispatch` (`telegram_editor_action`).
 * 2. Fires exact-to-the-second Cloudflare Cron Triggers (free tier includes up to 5 crons)
 *    and dispatches `repository_dispatch` (`scheduled_newsroom_slot`) to GitHub Actions,
 *    eliminating GitHub Actions native `on: schedule` delays and dropped runs.
 *
 * Required Cloudflare Worker Secrets / Environment Variables:
 *   - TELEGRAM_BOT_TOKEN       : Bot token from @BotFather
 *   - TELEGRAM_EDITOR_CHAT_ID  : Numeric Telegram chat ID of the authorized editor
 *   - TELEGRAM_WEBHOOK_SECRET  : Random secret passed to Telegram `setWebhook` secret_token
 *   - GITHUB_PAT               : Fine-grained GitHub token (Contents: Read & Write)
 *   - GITHUB_REPO              : e.g. "beratyukselen/autonomous-newsroom"
 *
 * Cloudflare Cron Triggers (UTC -> Istanbul = UTC+3):
 *   - "0 5 * * *"              -> 08:00 Istanbul (outages: GASKİ water outage auto-publish)
 *   - "30 5,9,12,15,17 * * *"  -> 08:30, 12:30, 15:30, 18:30, 20:30 Istanbul (news-slot)
 *   - "30 14 * * *"            -> 17:30 Istanbul (pharmacy: Şahinbey on-duty pharmacies)
 */

const ACK_LABELS = {
  publish: "🚀 Instagram'da yayınlanıyor (~25 sn)...",
  regen: "🎨 Yeni görsel varyasyonu hazırlanıyor (~30 sn)...",
  queue: "⏰ Sıraya ekleniyor...",
  edit: "✏️ Yeni açıklamayı metin olarak gönderin.",
  reject: "❌ Reddediliyor...",
};

const CRON_TASK_MAP = {
  "0 5 * * *": "outages",
  "30 14 * * *": "pharmacy",
  "30 5,9,12,15,17 * * *": "news-slot",
};

function toBase64Utf8(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  for (const b of bytes) {
    binary += String.fromCharCode(b);
  }
  return btoa(binary);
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
    if (request.method === "GET") {
      return new Response("Autonomous Newsroom Telegram Webhook & Cron OK", { status: 200 });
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

    // 3. Handle Text Commands (`/start`, `/status`, `/haber`, `/cancel`) and Caption Edit Replies
    if (update.message && typeof update.message.text === "string") {
      const chatId = String(update.message.chat?.id ?? "").trim();
      if (!authorizedChat || chatId !== authorizedChat) {
        return new Response("OK", { status: 200 });
      }

      const text = update.message.text.trim();
      if (text === "/haber" || text === "/tara") {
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
      if (text === "/start" || text === "/status") {
        payload = { action: "status", post_id: "", text_b64: "" };
      } else if (text === "/cancel") {
        payload = { action: "cancel", post_id: "", text_b64: "" };
      } else if (!text.startsWith("/")) {
        payload = {
          action: "text_reply",
          post_id: "",
          text_b64: toBase64Utf8(text),
        };
      }

      if (payload) {
        ctx.waitUntil(dispatchGitHubEvent(env, "telegram_editor_action", payload));
      }
    }

    return new Response("OK", { status: 200 });
  },
};
