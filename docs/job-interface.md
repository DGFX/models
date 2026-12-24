# Job interface

The pages of the test app start every run through this interface, and another product can use it in the same way. It is plain HTTP and JSON. Addresses are relative to the address of the app.

1. **Sign in once.** `POST /api/sign-in` with `{"token": "..."}`, the part behind `#` in a sign-in link. A token works once. Send the cookie of the answer with every request below.
2. **Send the file.** `POST /api/files` with `{"name": "garden.ply", "bytes": 248000320}` answers `{"id": "...", "received": 0}`. Then `PUT /api/files/<id>?offset=0` with the raw bytes, in one piece or in parts, one after the other. A request may take 150 seconds, so send a big file in parts. Every answer says how many bytes were `received`, the last one also how many `splats` the file has.
3. **Ask for the forecast.** `POST /api/forecast` with `{"model": "compressor", "file": "<id>", "settings": {"splats": 250000}}` answers `{"usd": 0.0072, "seconds": 103}`. For a sample send `"sample": "<id>"` in place of `"file"`.
4. **Start the job.** `POST /api/jobs` with the same body answers at once with the job of step 5.
5. **Ask how it is going.** `GET /api/jobs/<id>` answers:

   ```json
   {
     "id": "...", "model": "compressor", "settings": { "splats": 250000 },
     "state": "done", "step": "Writing the file", "progress": 1, "error": null,
     "forecast": { "usd": 0.0072, "seconds": 103 }, "usd": 0.0069, "seconds": 98.4,
     "input": { "name": "garden.ply", "bytes": 248000320, "splats": 1000000, "view_url": "..." },
     "result": { "name": "garden-250000.spz", "bytes": 6412882, "splats": 250000, "url": "...", "view_url": "..." },
     "started_at": "2026-12-24T04:26:00Z", "deleted_at": "2026-12-31T04:26:00Z"
   }
   ```

`state` is `queued`, `running`, `done` or `failed`. `progress` goes from 0 to 1. `usd` and `seconds` are the real numbers of the run and come when it ends. `url` is the file to download. `view_url` is a copy for viewers, in SPZ or compressed PLY. The files go away at `deleted_at`.

## Limits and errors

A file has at most 500 MB and 3 million splats. A person has 10 runs per hour and one at a time. The whole app has 2 USD per UTC day, traffic included, with one share for visitors and one for people who are signed in.

An error has a status of 400 or higher and `{"error": "One sentence for people."}`. When the money of the day is used up, the answer is 429 and also has `opens_at`. When only the traffic is used up, every address answers like that, except `POST /api/sign-in`, and a page answers with the same sentence as HTML.

## What the pages use on top

- `GET /api/models`, without sign-in: every `page.json` in the order of the start page, plus its `id`. Each sample has its finished run as `job`, or `null`, and there `input` also has the `camera` of the sample: `position` and `target`, three numbers each, in the coordinates of the file. A model has something to run when its entry has a `job`.
- `GET /api/jobs?model=<id>`: the runs of the signed-in person.
- `GET /api/status`: `signed_in`, `month_usd`, `today_usd`, `day_limit_usd` and `opens_at`.
- `POST /api/device-links`: a new sign-in link as `url` and `expires_at`. `POST /api/sign-out` ends the session.

Every other address that is not a file answers with the page itself. An unknown address under `/api/` is an error.
