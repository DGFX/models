import { RadioGroup } from "radix-ui";
import { type ChangeEvent, useEffect, useRef, useState } from "react";
import {
  ApiError,
  type Forecast,
  getForecast,
  type Job,
  type JobRequest,
  type Model,
  type NumberSetting,
  type Sample,
  type Setting,
  type Settings,
  startJob,
  uploadFile,
} from "../api";
import { count, duration, fileSize, localTime, usd } from "../format";
import { Link } from "../router";
import { useSession } from "../session";
import { getNearestAllowed, SettingField } from "./setting-field";

type Upload = {
  file: File;
  fraction: number;
  id?: string;
  splats?: number | null;
};

export function JobForm({
  model,
  sampleId,
  onSample,
  openedJob,
  activeJob,
  onStart,
}: {
  model: Model;
  sampleId: string | undefined;
  onSample: (id: string) => void;
  openedJob: Job | undefined;
  activeJob: Job | undefined;
  onStart: (job: Job) => void;
}) {
  const { status } = useSession();
  const samples = model.samples ?? [];
  const input = model.input;
  const [setByHand, setSetByHand] = useState<Settings>({});
  const [isOwnFile, setOwnFile] = useState(false);
  const [upload, setUpload] = useState<Upload>();
  const [problem, setProblem] = useState<ApiError>();
  const [isStarting, setStarting] = useState(false);
  const uploadAbort = useRef<AbortController>(undefined);
  useEffect(() => () => uploadAbort.current?.abort(), []);

  const file = isOwnFile
    ? upload
    : samples.find((sample) => sample.id === sampleId);
  const settings: Settings = Object.fromEntries(
    (model.settings ?? []).map((setting) => [
      setting.id,
      setByHand[setting.id] ?? getStartValue(setting, file),
    ]),
  );
  const source = isOwnFile
    ? upload?.id && { file: upload.id }
    : sampleId && { sample: sampleId };
  const request: JobRequest | null =
    status.signed_in && source && !isAhead(status.opens_at)
      ? { model: model.id, settings, ...source }
      : null;
  const { forecast, forecastProblem } = useForecast(request);
  const shownProblem = problem ?? forecastProblem;
  const opensAt = [status.opens_at, shownProblem?.opensAt].find(isAhead);

  const forgetValuesOfLastFile = () =>
    setSetByHand((known) => {
      const kept = { ...known };
      for (const setting of model.settings ?? []) {
        if (isStartFromFile(setting)) delete kept[setting.id];
      }
      return kept;
    });

  const onFile = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file || !input) return;
    setProblem(undefined);
    const isTypeRead = input.types.some((type) =>
      file.name.toLowerCase().endsWith(type),
    );
    if (!isTypeRead) {
      setProblem(
        new ApiError(`This page reads ${input.types.join(", ")} files.`, 0),
      );
      return;
    }
    if (file.size === 0 || file.size > input.max_bytes) {
      setProblem(
        new ApiError(
          file.size === 0
            ? "This file is empty."
            : `This file has ${fileSize(file.size)}. The limit is ${fileSize(input.max_bytes)}.`,
          0,
        ),
      );
      return;
    }

    uploadAbort.current?.abort();
    const abort = new AbortController();
    uploadAbort.current = abort;
    forgetValuesOfLastFile();
    setOwnFile(true);
    setUpload({ file, fraction: 0 });
    try {
      const received = await uploadFile(
        file,
        (fraction) => setUpload({ file, fraction }),
        abort.signal,
      );
      setUpload({ file, fraction: 1, ...received });
    } catch (error) {
      if (abort.signal.aborted) return;
      setProblem(error as ApiError);
      setUpload(undefined);
      setOwnFile(false);
    }
  };

  const onSource = (value: string) => {
    setProblem(undefined);
    forgetValuesOfLastFile();
    setOwnFile(value === "file");
    if (value !== "file") onSample(value.replace("sample:", ""));
  };

  const onSubmit = async () => {
    if (!request) return;
    setStarting(true);
    setProblem(undefined);
    try {
      onStart(await startJob(request));
    } catch (error) {
      setProblem(error as ApiError);
    }
    setStarting(false);
  };

  return (
    <form
      className="job-form"
      onSubmit={(event) => {
        event.preventDefault();
        onSubmit();
      }}
    >
      {openedJob && status.signed_in && <h2 className="lead">New run</h2>}
      {(status.signed_in || samples.length > 1) && (
        <RadioGroup.Root
          className="sources"
          aria-label="File"
          value={isOwnFile ? "file" : `sample:${sampleId}`}
          onValueChange={onSource}
        >
          {samples.map((sample) => (
            <SourceItem
              key={sample.id}
              value={`sample:${sample.id}`}
              name={sample.name}
              note="Sample"
            />
          ))}
          {upload && (
            <SourceItem
              value="file"
              name={upload.file.name}
              note={
                upload.id
                  ? [
                      fileSize(upload.file.size),
                      upload.splats && `${count(upload.splats)} splats`,
                    ]
                      .filter(Boolean)
                      .join(", ")
                  : `Sending and checking ${fileSize(upload.file.size)}, ${Math.floor(upload.fraction * 100)}% done`
              }
            />
          )}
        </RadioGroup.Root>
      )}

      {!status.signed_in && (
        <div className="notice">
          <p>
            <strong>Want to try your own file?</strong> A run costs money, so it
            needs a signed-in device.
          </p>
          <Link href="/sign-in" className="button">
            How to sign in
          </Link>
        </div>
      )}

      {status.signed_in && (
        <>
          {input && (
            <div className="own-file">
              <label className="button">
                {upload ? "Choose another file" : "Use your own file"}
                <input
                  type="file"
                  className="visually-hidden"
                  disabled={Boolean(opensAt)}
                  onChange={onFile}
                />
              </label>
              <p className="meta">
                {input.types.join(", ")} up to {fileSize(input.max_bytes)} and{" "}
                {count(input.max_splats)} splats. Only you see your files. They
                are deleted after 7 days.
              </p>
            </div>
          )}

          {(model.settings ?? []).map((setting) => (
            <SettingField
              key={setting.id}
              setting={setting}
              value={settings[setting.id] ?? setting.default}
              onChange={(value) =>
                setSetByHand((known) => ({ ...known, [setting.id]: value }))
              }
            />
          ))}

          <div className="start">
            {opensAt ? (
              <p className="problem" role="alert">
                <strong>
                  Today's {usd(status.day_limit_usd)} are used up.
                </strong>{" "}
                Runs open again on {localTime(opensAt)}.
              </p>
            ) : (
              <p className="forecast" aria-live="polite">
                {forecast ? (
                  <>
                    This run costs about <strong>{usd(forecast.usd)}</strong>{" "}
                    and takes about {duration(forecast.seconds)}.
                  </>
                ) : isOwnFile && !upload?.id ? (
                  "The cost shows when your file has arrived."
                ) : shownProblem ? (
                  "No forecast"
                ) : (
                  "Working out the cost"
                )}
              </p>
            )}
            <button
              type="submit"
              className={openedJob?.result ? "button" : "button button-main"}
              disabled={
                !forecast ||
                isStarting ||
                Boolean(activeJob) ||
                Boolean(opensAt)
              }
            >
              Start
            </button>
            {activeJob && (
              <p className="meta">
                One run at a time.{" "}
                {activeJob.id !== openedJob?.id && (
                  <Link href={`/${model.id}?run=${activeJob.id}`}>
                    See the one that is going
                  </Link>
                )}
              </p>
            )}
            {shownProblem && !opensAt && (
              <p className="problem" role="alert">
                {shownProblem.message}
              </p>
            )}
          </div>
        </>
      )}
    </form>
  );
}

function isStartFromFile(
  setting: Setting,
): setting is NumberSetting & { share_of_splats: number } {
  return setting.type === "number" && setting.share_of_splats !== undefined;
}

function getStartValue(setting: Setting, file: Upload | Sample | undefined) {
  if (!isStartFromFile(setting) || !file) return setting.default;
  if ("credit" in file)
    return file.job?.settings[setting.id] ?? setting.default;
  if (!file.splats) return setting.default;
  return getNearestAllowed(setting, file.splats * setting.share_of_splats);
}

function isAhead(time: string | null | undefined) {
  return Boolean(time && Date.parse(time) > Date.now());
}

function SourceItem({
  value,
  name,
  note,
}: {
  value: string;
  name: string;
  note: string;
}) {
  return (
    <RadioGroup.Item value={value} className="source">
      <span className="radio">
        <RadioGroup.Indicator className="radio-dot" />
      </span>
      <span className="source-name">{name}</span>
      <span className="meta">{note}</span>
    </RadioGroup.Item>
  );
}

function useForecast(request: JobRequest | null) {
  const [answer, setAnswer] = useState<{
    key: string;
    forecast?: Forecast;
    problem?: ApiError;
  }>();
  const key = request ? JSON.stringify(request) : "";

  useEffect(() => {
    if (!key) return;
    const abort = new AbortController();
    const settled = setTimeout(async () => {
      try {
        const forecast = await getForecast(JSON.parse(key), abort.signal);
        setAnswer({ key, forecast });
      } catch (error) {
        if (!abort.signal.aborted) {
          setAnswer({ key, problem: error as ApiError });
        }
      }
    }, 300);
    return () => {
      abort.abort();
      clearTimeout(settled);
    };
  }, [key]);

  const current = answer?.key === key ? answer : undefined;
  return { forecast: current?.forecast, forecastProblem: current?.problem };
}
