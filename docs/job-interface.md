# Job interface

Plain HTTP and JSON. The pages of the test app start every run through it, and another product can do the same. Addresses are relative to the address of the app.

1. **Sign in once.** `POST /api/sign-in` with `{"token": "..."}`, the part behind `#` in a sign-in link. A token works once. Send the cookie of the answer with every request below.
2. **Send the file.** `POST /api/files` with `{"name": "garden.ply", "bytes": 248000320}` answers with an `id`. Then `PUT /api/files/<id>?offset=0` with the raw bytes. A request may take 150 seconds, so send a big file in parts, one after the other. Every answer says how many bytes were `received`, the last one also how many `splats` the file has.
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

`state` is `queued`, `running`, `done` or `failed`. `progress` goes from 0 to 1. `usd` and `seconds` are the real numbers and come when the run ends. `url` is the file to download, `view_url` a copy for viewers in SPZ or compressed PLY. The files go away at `deleted_at`.

An error has a status of 400 or higher and `{"error": "One sentence for people."}`. When the money or the traffic of the day is used up, the status is 429 and `opens_at` says when the app opens again.

**Limits:** 500 MB and 3 million splats per file, 10 runs per hour and one at a time per person, 2 USD per UTC day for the whole app.

The pages also use `GET /api/models`, `GET /api/jobs?model=<id>`, `GET /api/status`, `POST /api/device-links` and `POST /api/sign-out`. [web/src/api.ts](../web/src/api.ts) holds the form of every answer.
