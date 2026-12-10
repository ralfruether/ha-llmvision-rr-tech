# Changelog

## 1.7.2.29 - 2026-12-10

### Fixed

- Provider error responses without an error message (for example an empty or HTML
  body from a gateway) are reported as `HTTP <status>: <start of the body>` or
  `HTTP <status> with empty response body` instead of `Unknown error`. The excerpt is
  stripped of HTML, limited to 200 characters, and API keys or authorization values
  in it are redacted.
- Requests are repeated once, after 2 s, when the provider answers with HTTP 408, a
  5xx status, or an error without a message (except 401, 403 and 404). The retry is
  logged at INFO level with the status. Other error responses, such as 400 or 429,
  are not retried. Each attempt gets the full request timeout, so a failing call can
  now take about twice as long before it fails (four times with a fallback provider
  configured). A retried 5xx may be billed twice if the provider processed it.
  AWS Bedrock is unchanged.

## 1.7.2.28 - 2026-11-22

### Fixed

- Provider requests are retried up to two times (after 0.5 s and 1 s) when the
  connection to the provider cannot be established, for example when the server
  closes the TLS handshake. The request was not sent in that case, so a retry cannot
  duplicate it. Certificate errors, timeouts and error responses are not retried.
  Each attempt gets the full request timeout. Retries are logged at INFO level.

## 1.7.2.27 - 2026-11-06

### Fixed

- Timeline event defaults use elapsed UTC minutes across daylight-saving changes.
  New reversed intervals are rejected (zero-duration events remain supported).
  Calendar refresh and range queries skip invalid historical intervals with a
  warning, without repairing, rewriting, or deleting stored records. Valid events
  crossing the repeated hour remain visible; calendar reads do not run retention.
  Existing lifecycle retention and maintenance are unchanged.

## 1.7.2.26 - 2026-10-25

### Fixed

- `pretrigger_frame`: the capture time stated in the prompt is computed in UTC, so it
  is no longer an hour off when a DST change falls between the previous capture and
  the current call. Whether the frame is used, and its age, were not affected.

## 1.7.2.25 - 2026-10-25

### Added

- `stream_analyzer_pro` option `pretrigger_frame` (off by default) with
  `pretrigger_max_age` (60-3600 s, default 900). The last captured frame of a camera's
  previous successful analysis is kept in memory and sent first in the camera's next
  analysis, labeled `<camera>-vortrigger`, drawn with the same polylines but without
  face labels, and outside `max_frames`. A prompt paragraph states its capture time,
  its age, and which household members local face recognition identified in that
  previous analysis (face matches only, never appearance matches or model output).
  This lets the model tell an object that was already parked in the private zone from
  one that just arrived. Requires exactly one camera. Frames older than the max age,
  captured after this call was triggered, cached for another provider, or larger than
  4 MiB are not used, a failed model call never becomes context, and an older call
  finishing late never replaces a newer frame or a newer opt-out. Skipped for Groq
  (one image per request). The response
  gets `pretrigger: {used, age_s}`; with `storage_path` the frame is also stored as
  `<camera>-vortrigger.jpg`. The cache lives in RAM only and is lost on restart.

## 1.7.2.24 - 2026-10-24

### Changed

- `llmvision.store_analysis_record` writes `analysis.json` with mode 0640 instead of
  0600, so a separate non-root reader in the evidence directory's group (for example
  an archive uploader) can read records. Other users still get no access. If the
  file system refuses `chmod`, the record keeps its default mode (0600 on local file
  systems) as before. Records written earlier keep 0600 until they are rewritten.

## 1.7.2.23 - 2026-10-11

### Changed

- The face service is reached over HTTPS only. A new optional setting **Face service
  certificate fingerprint (SHA-256)** pins the service's own certificate; it is
  required for private/loopback IP addresses and `.local`/`.lan` hosts, which cannot
  have a publicly trusted certificate. Plain `http://` URLs are no longer accepted.
  Existing entries with an `http://` URL (or a LAN URL without fingerprint) are not
  silently disabled: identification reports `face_service: error:misconfigured` until
  the URL and fingerprint are updated under **LLM Vision Settings → Reconfigure**.
- Face service timeouts raised to 30 seconds (45 seconds for the camera slug
  `haustuer`) for the larger person detector (YOLO26l; YOLO26s for the front door).
  The timeout is sent as `deadline_s`, so the service drops requests that are still
  queued when Home Assistant has given up. In stream mode a follow-up capture of the
  same camera can now start up to 30 (45) seconds later.

### Added

- New `face_service` error reason `tls` for a certificate that does not match the
  pinned fingerprint or a failed TLS handshake.

## 1.7.2.22 - 2026-10-10

### Added

- Added two admin-only, read-only REST endpoints for the records written by
  `llmvision.store_analysis_record` below `/media/llmvision/camera-analysis`:
  `GET /api/llmvision/analysis_records` (ids, modification time and size since a
  time) and `GET /api/llmvision/analysis_records/<analysis id>` (the stored
  `analysis.json`). Home Assistant's media endpoints serve only images, video and
  audio, so the records could not be read remotely before; automation traces are
  limited to the last runs and are lost on an unclean restart. Non-admin users get
  403, symlinks are never followed, and records above 4 MB are refused (413).

## 1.7.2.21 - 2026-10-08

### Changed

- The face service request for the camera slug `haustuer` now has a 40-second
  timeout; all other cameras keep 20 seconds. Since appearance re-identification,
  front-door requests queued behind other cameras took up to 35 s, and the timeout
  then dropped recognized household members, so the alarm went out without names.
  In stream mode a follow-up `haustuer` capture can now start up to 40 seconds later.

## 1.7.2.20 - 2026-10-07

### Added

- Added `llmvision.store_analysis_record`: writes `analysis.json` (for example the
  automation's notification decision and the complete analyzer response) into a
  directory below `/media/llmvision`, typically the evidence directory next to the
  clip and snapshots, so analyses can be evaluated later. The directory is confined
  to `/media/llmvision`, the file name is fixed, the record must be a JSON object (or
  a JSON string of one) of at most 4 MB, and the file is replaced atomically.

### Changed

- Raised the face service request timeout from 12 to 20 seconds. Long front-door
  clips (and requests queued behind other cameras) regularly took 12-30 s, and a
  timeout drops the face result for the whole analysis. In stream mode a follow-up
  capture of the same camera can now start up to 20 seconds later.

## 1.7.2.19 - 2026-10-06

### Added

- Added appearance re-identification fields to the `identify_persons` service
  response (shadow mode): `appearance_persons` (best match per name with `score`,
  `tier`, `qualifies`, `seed_face_score`, `seed_age_s`, `same_camera`),
  `person_tracks`, `unnamed_tracks` and `reid`. They come from the face service's
  new optional `[reid]` mode, which names person tracks without a usable face when
  their appearance (mostly clothing) closely matches someone the face service
  recognized shortly before. The client validates them strictly and separately from
  `persons`: an invalid appearance part is ignored without affecting the face result.
  Appearance names never reach `persons`, the prompt or the frame labels. The track
  counts are `null` whenever a clip has no appearance data, so a check such as
  `unnamed_tracks == 0` cannot pass on missing data. See
  `docs/face_identification.md`.

## 1.7.2.18 - 2026-10-04

### Fixed

- Fixed `record_codec: copy` losing the whole clip when the camera stream stalls.
  A stalled RTSP stream keeps the connection open, so ffmpeg ignores SIGTERM, is
  killed after the stop timeout, and a regular mp4 has no index then; the clip was
  deleted and the face service got `error:no_clip`. Copy clips are now written as
  fragmented mp4 (a fragment at every keyframe and at least every second), so a
  killed recording keeps everything up to the stall. After recording, every copy
  clip is rewritten container-only into a regular `+faststart` mp4 (H.265 tagged
  `hvc1` as before); if that fails, the playable fragmented clip is kept. A killed
  clip without any fragment is still removed, and cancelled captures still delete
  their clip. The `h264` transcode is unchanged. Verified with real ffmpeg against
  a stalled RTSP stream (mediamtx with a frozen publisher): before, 22 MB without an
  index; now a playable clip of the 5 s before the stall.

## 1.7.2.17 - 2026-10-04

### Added

- Added `record_codec` to `stream_analyzer_pro`. `h264` (default) keeps the current
  phone-friendly H.264 transcode. `copy` stores the original camera stream without
  re-encoding: native resolution, compressed only once, little CPU on the Home
  Assistant host. The local face service then gets the same full-resolution input it
  was evaluated on. Stream-copied H.265 clips are retagged from `hev1` to `hvc1` (container
  only) so iPhones play them. `record_fps` and `record_scale` (other than 0) are
  rejected with `copy`. Face labels keep their timing: the copied clip and the
  analyzed frames come from the same ffmpeg session and start at the same keyframe.

### Changed

- `record_scale` no longer pre-fills 1920 in the service UI (an empty value still means
  1920 for `h264`), so ticking the field does not break `record_codec: copy`.

## 1.7.2.16 - 2026-10-02

### Fixed

- Fixed face-service name labels being drawn about half a second behind the person
  on `stream_analyzer_pro` and `video_analyzer_pro` frames. ffmpeg's `fps` filter
  keeps the last frame of each output slot, so frame n shows the scene at about
  (n + 0.5) / fps, not n / fps (measured +0.47 s at fps 1 on real recordings).
  Labels now use that time and only face samples within ±0.25 s, so a label is
  no longer borrowed from a moment the person has already moved on.

## 1.7.2.15 - 2026-10-02

### Added

- Added optional known-person identification for `video_analyzer_pro` and
  `stream_analyzer_pro` via a local face service (`identify_persons`). New optional
  Settings fields `face_service_url` and `face_service_token`. Recognized household
  members are marked with a green name label on the frames sent to the model (the
  exposed key frame stays clean) and named in one prompt paragraph; responses gain
  `persons`, `face_service` and `face_service_ms`. Failures never stop the analysis.
  See [docs/face_identification.md](docs/face_identification.md), including the
  privacy notes and why identities must not drive locks or alarms.

## 1.7.2.14 - 2026-09-27

### Fixed

- Fixed exposed key frames being deleted by timeline snapshot cleanup while the
  analyzer request was still running, which made notifications fail to attach
  the returned `key_frame` (`No such file or directory`). All timeline instances
  now share one pending-snapshot list and cleanup lock, and analyzers protect
  their key frame from the moment it is written until the timeline event is
  saved or the request fails.

## 1.7.2.13 - 2026-09-26

### Fixed

- Fixed `video_analyzer_pro` sending the selected key frame to the model without
  the private-zone polylines. Every analyzed frame now carries the polylines,
  including the frames written to `storage_path` and the `debug_polylines`
  snapshots and debug information. The exposed key frame remains a clean copy.

## 1.7.2.12 - 2026-09-26

### Added

- Added per-camera capture serialization for `stream_analyzer_pro`, allowing a
  new recording to start while an earlier request is still being analyzed.
- Added optional `coalesce_while_recording` and `motion_entity` service fields.
  Coalescing retains at most one follow-up capture per camera and rechecks motion
  immediately before the follow-up starts.
- Added explicit `capture.status` metadata for completed, coalesced, and skipped
  coalescing requests.

### Fixed

- Prevented overlapping `stream_analyzer_pro` recordings for the same camera
  without serializing unrelated cameras.
- Ensured capture locks and pending follow-up state are released after failures
  and cancellation, including background clip finalization.
- Prevented duplicate camera entities in one request from opening overlapping
  captures.
