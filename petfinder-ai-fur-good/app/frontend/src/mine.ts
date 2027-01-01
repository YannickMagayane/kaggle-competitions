// The sponsor's payment keys, kept in this browser only. They open the news of the sponsored pets, without an account.
const PLACE = "long-wait-club-keys";
const KEY = /[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/gi;
const MOST = 20; // the server answers for 20 keys at once

/** Valid keys in any text, newest first, without repeats. */
export const keysIn = (text: string) => [...new Set((text.match(KEY) ?? []).map((k) => k.toLowerCase()))].slice(0, MOST);

export function savedKeys(): string[] {
  try { return keysIn(localStorage.getItem(PLACE) ?? ""); } catch { return []; }
}

/** Returns false if the browser refuses to keep it, for example in a private window. */
export function saveKeys(text: string): boolean {
  try {
    localStorage.setItem(PLACE, keysIn(`${text} ${savedKeys().join(" ")}`).join(" "));
    return true;
  } catch { return false; }
}

/** A private link that opens the same news on another device. The part after # is never sent to a server. */
export const privateLink = (keys: string[]) => `${location.origin}/#/my/${keys.join(",")}`;
