// Calls to the API. Every failure becomes an Error whose message can be shown as is.
import type { Facts } from "./risk";

export type Pet = Facts & { id: number; need: string; goal: number; adopted: boolean; risk: number; shelter: string; city: string; raised: number; pictures: string[] };
export type News = { text: string; created: string };
export type PetWithNews = Pet & { updates: News[]; public: boolean };
export type Mine = { id: number; amount: number; monthly: boolean; created: string; pet: PetWithNews; next: Pet | null };
export type Group = { slug: string; label: string; pets: number; missing: number; first: string[] };
export type Pledged = { used: number; gifts: { id: number; pet: string; amount: number }[] };
export type Listing = { id: number; name: string; adopted: boolean; pictures: string[] };
export type Page = { count: number; next: string | null; results: Pet[] };
export type Session = { shelter: string | null; city: string | null; active: boolean; manager: boolean };
export type ManagedShelter = { id: number; name: string; city: string; account: string; active: boolean; created: string; pets: number };
export type Overview = { pets: number; adopted: number; photos: number; gifts: number; raised: number; shelters: ManagedShelter[] };
export type ManagedPet = { id: number; name: string; risk: number; raised: number; goal: number; adopted: boolean; pictures: string[] };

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
      method, signal: AbortSignal.timeout(body instanceof FormData ? 60000 : 15000), headers: { "X-CSRFToken": token, ...(body instanceof FormData ? {} : { "Content-Type": "application/json" }) },
      body: body === undefined ? undefined : body instanceof FormData ? body : JSON.stringify(body),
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
export const getPet = (id: number) => call<PetWithNews>(`pets/${id}/`);
export const getMine = (keys: string[]) => call<Mine[]>("sponsorships/", "POST", { keys });
export const getGroups = () => call<Group[]>("groups/");
export const pledge = (body: { key: string; group: string; company: string; asked: number; website: string }) => call<Pledged>("pledges/", "POST", body);
export const getListings = () => call<Listing[]>("shelter/pets/");
export const addNews = (id: number, text: string) => call<News>(`pets/${id}/updates/`, "POST", { text });
export const setAdopted = (id: number, adopted: boolean) => call<{ adopted: boolean }>(`pets/${id}/adopted/`, "PUT", { adopted });
export const getSession = () => call<Session>("session/");
export const signIn = (username: string, password: string) => call<Session>("session/login/", "POST", { username, password });
export const register = (body: { email: string; password: string; shelter: string; city: string; website: string }) =>
  call<Session>("session/register/", "POST", body);
export const addPhoto = (id: number, photo: Blob) => {
  const form = new FormData();
  form.append("photo", photo, "pet.jpg");
  return call<{ url: string }>(`pets/${id}/photos/`, "POST", form);
};
export const removePhoto = (url: string) => call<null>(`photos/${url.split("/").pop()!.replace(".jpg", "")}/`, "DELETE");
export const getOverview = () => call<Overview>("manage/");
export const getShelterPets = (id: number) => call<ManagedPet[]>(`manage/shelters/${id}/`);
export const setActive = (id: number, active: boolean) => call<ManagedShelter>(`manage/shelters/${id}/`, "PUT", { active });
export const dropPhoto = (url: string) => call<null>(`manage/photos/${url.split("/").pop()!.replace(".jpg", "")}/`, "DELETE");
export const signOut = () => call<Session>("session/", "DELETE");
