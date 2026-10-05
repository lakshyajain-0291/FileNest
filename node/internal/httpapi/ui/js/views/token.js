// Token screen, shown when the node answers 401: this browser is on
// another machine and must present an access token.

import { h, icon, replace } from "../dom.js";
import { api, describe, forgetToken, getToken, setToken } from "../api.js";

export function mount(root, { onDone }) {
  const hadToken = Boolean(getToken());
  const input = h("input", {
    id: "token", type: "password", name: "token", autocomplete: "off", spellcheck: "false",
    required: true, "aria-describedby": "token-help",
  });
  const message = h("div", { class: "token-message", "aria-live": "assertive" });
  const submit = h("button", { type: "submit", class: "btn primary" }, "Continue");

  if (hadToken) {
    forgetToken();
    message.append(h("p", { class: "field-error" }, "The token this browser had is no longer accepted. Ask for a new one."));
  }

  const form = h("form", { class: "token-card", onsubmit: async (e) => {
    e.preventDefault();
    const token = input.value.trim();
    if (!token) return;
    submit.disabled = true;
    replace(message);
    setToken(token);
    try {
      await api.status();
      onDone();
    } catch (err) {
      forgetToken();
      submit.disabled = false;
      const text = err.code === "unauthenticated"
        ? "That token was not accepted. Check it for typos, or ask for a new one."
        : describe(err).title;
      replace(message, h("p", { class: "field-error" }, text));
      input.select();
    }
  } },
  h("div", { class: "token-icon" }, icon("key")),
  h("h1", null, "Enter your access token"),
  h("p", { class: "lede" },
    "This FileNest node runs on another computer, so it asks for a token before it shows its files. ",
    "Ask the person who runs it; they create one with ",
    h("code", null, "filenest token create --name <your name>"), "."),
  h("label", { for: "token" }, "Access token"),
  input,
  message,
  submit,
  h("p", { id: "token-help", class: "help" },
    "This browser remembers the token until you choose Forget access token at the bottom of the page."));

  root.append(h("section", { class: "token-view" }, form));
  input.focus();
}
