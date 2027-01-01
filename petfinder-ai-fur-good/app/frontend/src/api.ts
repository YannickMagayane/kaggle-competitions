// Calls to the API. Every failure becomes an Error whose message can be shown as is.
import type { Facts } from "./risk";

export type Pet = Facts & { id: number; need: string; goal: number; adopted: boolean; risk: number; shelter: string; city: string; raised: number };
export type Page = { count: number; next: string | null; results: Pet[] };
export type Session = { shelter: string | null };

/** First readable message in an error answer from the API. */
function messageOf(data: unknown): string | null {
  if (typeof data === "string") return data;
  if (Array.isArray(data)) return messageOf(data[0]);
  if (data && typeof data === "object") {
    const [key, value] = Object.entries(data)[0] ?? [];
    const text = messageOf(value);
    return text && key !== "detail" && key !== "non_field_errors" ? `${key!.replace("_", " ")}: ${text}` : text;
  }
  return null;
}

async function call<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const token = document.cookie.match(/csrftoken=([^;]+)/)?.[1] ?? "";
  let answer: Response;
  try {
    answer = await fetch(`/api/${path}`, {
      method, signal: AbortSignal.timeout(15000), headers: { "Content-Type": "application/json", "X-CSRFToken": token },
      body: body === undefined ? undefined : JSON.stringify(body),
    });
  } catch {
    throw new Error("The server does not answer. Check your connection and try again.");
  }
  const data = await answer.json().catch(() => null);
  if (!answer.ok) throw new Error(answer.status === 429 ? "Too many tries. Wait a minute, then try again." : messageOf(data) ?? "Something went wrong on our side. Try again.");
  return data as T;
}

export const getPets = (species: string, page: number) => call<Page>(`pets/?page=${page}${species && `&species=${species}`}`);
export const addPet = (pet: Facts & { need: string; goal: number }) => call<Pet>("pets/", "POST", pet);
export const sponsorPet = (id: number, body: { key: string; amount: number; monthly: boolean; sponsor: string; website: string }) =>
  call<{ raised: number }>(`pets/${id}/sponsor/`, "POST", body);
export const getSession = () => call<Session>("session/");
export const signIn = (username: string, password: string) => call<Session>("session/login/", "POST", { username, password });
export const signOut = () => call<Session>("session/", "DELETE");
