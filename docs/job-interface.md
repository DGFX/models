# Job interface

The pages of the test app start every run through this interface. It is plain HTTP and JSON, so another product can use it in the same way. All addresses are relative to the address of the app.

1. **Sign in once.** `POST /api/sign-in` with `{"token": "..."}`. The token is the part of a sign-in link after the `#`, and it works once. The answer sets a cookie. Send this cookie with every request below.
2. **Send the file.** `POST /api/files` with `{"name": "garden.ply", "bytes": 248000320}` answers `{"id": "...", "received": 0}`. Then `PUT /api/files/<id>?offset=0` with the raw bytes, in one piece or in parts, one after the other. A request may take 150 seconds at most, so send a big file in parts. Every answer says how many bytes were `received`. The last one also says how many `splats` the file has.
3. **Ask for the forecast.** `POST /api/forecast` with `{"model": "compressor", "file": "<id>", "settings": {"splats": 250000}}` answers `{"usd": 0.0021, "seconds": 24}`. To use a sample, send `"sample": "<id>"` in place of `"file"`.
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
     "forecast": { "usd": 0.0021, "seconds": 24 },
     "usd": 0.0019,
     "seconds": 21,
     "input": { "name": "garden.ply", "bytes": 248000320, "splats": 1000000, "view_url": "..." },
     "result": { "name": "garden-250000.sog", "bytes": 3831882, "splats": 250000, "url": "...", "view_url": "..." },
     "started_at": "2026-12-24T04:26:00Z",
     "deleted_at": "2026-12-31T04:26:00Z"
   }
   ```

   `state` is `queued`, `running`, `done` or `failed`. `progress` goes from 0 to 1. `error` is one sentence for people. `usd` and `seconds` are the real numbers of this run and come when it ends. `url` is the file to download, and `view_url` is a copy made for viewers.

An error has a status code of 400 or higher and `{"error": "One sentence for people."}`. When the money of the day is used up, the answer also has `opens_at`.

`GET /api/models` needs no sign-in. It lists the models with their state, the files and settings they accept, and their finished samples, each with a job like the one above.

The pages also use `GET /api/jobs?model=<id>` for the runs of the signed-in person, `GET /api/status` for `signed_in`, `month_usd`, `today_usd`, `day_limit_usd` and `opens_at`, `POST /api/device-links` for a new sign-in link as `url` and `expires_at`, and `POST /api/sign-out`.
