# Job interface

The pages of the test app start every run through this interface. It is plain HTTP and JSON, so another product can use it in the same way. All addresses are relative to the address of the app.

1. **Sign in once.** `POST /api/sign-in` with `{"token": "..."}`. A sign-in link looks like `/sign-in#<token>`. Each token works once. The answer sets a cookie. Send this cookie with every request below.
2. **Send the file.** `POST /api/files` with `{"name": "garden.ply", "bytes": 248000320}` answers `{"id": "...", "received": 0}`. Then `PUT /api/files/<id>?offset=0` with the raw bytes, in one piece or in parts, one after the other. A request may take 150 seconds at most, so send a big file in parts. Every answer says how many bytes were `received`. The last one also says how many `splats` the file has.
3. **Ask for the forecast.** `POST /api/forecast` with `{"model": "compressor", "file": "<id>", "settings": {"splats": 250000}}` answers `{"usd": 0.0072, "seconds": 103}`. To use a sample, send `"sample": "<id>"` in place of `"file"`.
4. **Start the job.** `POST /api/jobs` with the same body answers at once with the job from step 5.
5. **Ask how it is going.** `GET /api/jobs/<id>` answers:

   ```json
   {
     "id": "...",
     "model": "compressor",
     "state": "done",
     "step": "Writing the file",
     "progress": 1,
     "error": null,
     "settings": { "splats": 250000 },
     "forecast": { "usd": 0.0072, "seconds": 103 },
     "usd": 0.0069,
     "seconds": 98.4,
     "input": { "name": "garden.ply", "bytes": 248000320, "splats": 1000000, "view_url": "..." },
     "result": { "name": "garden-250000.spz", "bytes": 6412882, "splats": 250000, "url": "...", "view_url": "..." },
     "started_at": "2026-12-24T04:26:00Z",
     "deleted_at": "2026-12-31T04:26:00Z"
   }
   ```

   `state` is `queued`, `running`, `done` or `failed`. `progress` goes from 0 to 1. `error` is one sentence for people. `usd` and `seconds` are the real numbers of this run and come when it ends. `url` is the file to download, and `view_url` is a copy made for viewers, in SPZ or compressed PLY. A job on a sample also has the `camera` of the sample in `input`: `position` and `target`, three numbers each, in the coordinates of the file. Files and results go away at `deleted_at`.

**Limits.** 500 MB and 3 million splats for a file, 10 runs per hour and one at a time for a person, 2 USD per UTC day for the whole app. Traffic counts too, with one share for visitors who are not signed in and one for people who are.

An error has a status code of 400 or higher and `{"error": "One sentence for people."}`. When the money of the day is used up, the answer is 429 and also has `opens_at`. When the traffic of the day is used up, every address answers like that, except `POST /api/sign-in`, and a page answers with the same sentence as HTML.

`GET /api/models` needs no sign-in. It answers a list in the order of the start page. An entry is the `page.json` of the model as written, plus its `id`, and each sample has its finished job as `job`, or `null`. A model has something to run when its entry has a `job`.

The pages also use `GET /api/jobs?model=<id>` for the runs of the signed-in person, `GET /api/status` for `signed_in`, `month_usd`, `today_usd`, `day_limit_usd` and `opens_at`, `POST /api/device-links` for a new sign-in link as `url` and `expires_at`, and `POST /api/sign-out`. Every other address that is not a file answers with the page itself, and an unknown address under `/api/` is an error.
