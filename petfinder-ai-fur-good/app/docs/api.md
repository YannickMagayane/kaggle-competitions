# API

JSON only, under `/api/`. Amounts are whole Malaysian ringgit. Errors come with a 4xx status and either `{"detail": "..."}` or one list of messages per field.

| Method and path | Who | What |
|---|---|---|
| `GET /pets/?species=1&page=1` | Anyone | Pets still waiting, highest risk first, 13 per page. `species`: 1 dog, 2 cat. `breed`: number in `shared/breeds.json`, 0 for any other |
| `POST /pets/` | Shelter | Adds a pet. The server computes `risk` and ignores any value sent |
| `POST /pets/<id>/sponsor/` | Anyone, 10 per minute | Simulated payment |
| `GET /pets/<id>/` | Anyone | One pet with its 10 latest `updates`. Adopted pets keep their page |
| `POST /pets/<id>/updates/` | Its shelter | News: `{"text": "..."}`, 500 characters at most |
| `PUT /pets/<id>/adopted/` | Its shelter | `{"adopted": true}`, or false after a mistake |
| `GET /shelter/pets/` | Shelter | Its pets: `id`, `name`, `adopted` |
| `POST /sponsorships/` | Who holds the keys, 30 per minute | `{"keys": [...]}`, 20 at most: the sponsored pets with their news, and `next`, another pet to help once the first needs nothing more |
| `GET /groups/` | Anyone | Groups that a company can sponsor: pets in need, ringgit missing |
| `POST /pledges/` | Anyone, same limit as payments | Simulated payment of a company for a group |
| `POST /pets/<id>/photos/` | Its shelter, 30 per minute | One file, `photo`: JPEG, PNG or WebP, 4 MB at most, 5 per pet. Answers its `url` |
| `DELETE /photos/<id>/` | Its shelter | Removes a photo and its file |
| `POST /session/register/` | Anyone, 5 per hour | New shelter: `email`, `password`, `shelter`, `city`. Signs it in |
| `GET /manage/` | Managers | Totals of the site and its latest 200 shelters |
| `GET`, `PUT /manage/shelters/<id>/` | Managers | Pets of a shelter; `{"active": false}` suspends it, `true` restores it |
| `DELETE /manage/photos/<id>/` | Managers | Removes any photo |
| `GET /session/` | Anyone | `{"shelter": name or null}`, and sets the CSRF cookie |
| `POST /session/login/` | Anyone, 5 per minute | `username` (the email, for shelters), `password` |
| `DELETE /session/` | Anyone | Signs out |

A sign-in, and any request sent while signed in that changes something, needs the `csrftoken` cookie's value in the `X-CSRFToken` header.

## Sponsor a pet

```json
{"key": "6f0c…", "amount": 25, "monthly": true, "sponsor": "Aina"}
```

- `key`: a UUID made by the browser, new for each payment and kept for its retries.
- `amount`: 5 to 1000, and never more than what is missing. When less than 5 is missing, 5 is accepted.
- `sponsor`: optional first name, 40 characters at most.

| Status | Meaning |
|---|---|
| 201 | Payment saved: `{"simulated": true, "raised": 145}` |
| 200 | This key was already saved for the same pet and amount, nothing was added |
| 400 | Invalid field |
| 404 | No such pet |
| 409 | The pet was just adopted, its goal is reached, the amount is more than what is missing, or the key was used for another payment |
| 429 | Too many requests, wait a minute |

## Sponsor a group

```json
{"key": "6f0c…", "group": "not_vaccinated", "company": "Kedai Demo", "asked": 500}
```

`asked` is the most the company gives, 50 to 20000. The money goes to the highest risk first, each pet up to its goal. The answer holds `used`, what was really needed, and `gifts`, one line per pet. Same status codes as above.

## Suspended shelters

A new shelter is active at once. A manager can suspend it, then restore it. While it is suspended, it can sign in but cannot add pets, photos or news (403), and only its own account and the managers see its pets: for everyone else, the lists leave them out, and the page, the photos and the payments answer 404. `active` in the session and `public` in the page of a pet say where it stands.

## Shared pages

`/p/<id>/` is the page of a pet. The server adds its title, text and image for the previews of WhatsApp and Facebook.

## Fields of a pet

| Field | Values |
|---|---|
| `name` | Text, 40 characters at most |
| `species` | 1 dog, 2 cat |
| `age_months` | 0 to 255 |
| `gender` | 1 male, 2 female, 3 group of both |
| `size` | 1 small, 2 medium, 3 large, 4 extra large |
| `fur` | 1 short, 2 medium, 3 long |
| `color` | 1 black, 2 brown, 3 golden, 4 yellow, 5 cream, 6 gray, 7 white |
| `colors` | Number of colors, 1 to 3 |
| `mixed_breed`, `has_video` | true or false |
| `vaccinated`, `dewormed`, `sterilized` | 1 yes, 2 no, 3 not sure |
| `health` | 1 healthy, 2 minor injury, 3 serious injury |
| `quantity` | Pets in the listing, 1 to 20 |
| `fee` | Adoption fee, 0 to 3000 |
| `photos` | Number of photos, 0 to 30 |
| `description` | Text, 3000 characters at most |
| `need`, `goal` | What the money pays for, and how much: 10 to 5000 |
| `id`, `risk`, `adopted`, `shelter`, `city`, `raised` | Set by the server |
