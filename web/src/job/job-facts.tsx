import type { Job, Model } from "../api";
import { count, duration, fileSize, localTime, usd } from "../format";
import { useSession } from "../session";

export function FileNumbers({ job, isOwn }: { job: Job; isOwn: boolean }) {
  const { input, result } = job;
  const timesSmaller = result ? input.bytes / result.bytes : 0;
  return (
    <div className="numbers">
      <div>
        <p className="lead">{fileSize(input.bytes)}</p>
        <p>{input.splats === null ? "" : `${count(input.splats)} splats`}</p>
        <p className="meta file-name">{input.name}</p>
      </div>
      {result && (
        <div>
          <p className="lead">{fileSize(result.bytes)}</p>
          <p>{count(result.splats)} splats</p>
          {timesSmaller >= 2 && (
            <p>
              <strong>{count(Math.round(timesSmaller))} times smaller</strong>
            </p>
          )}
          <p className="meta file-name">{result.name}</p>
          <a
            href={result.url}
            download={result.name}
            className={isOwn ? "button button-main" : "button"}
          >
            Download
          </a>
        </div>
      )}
    </div>
  );
}

export function JobFacts({ job, model }: { job: Job; model: Model }) {
  const { status } = useSession();
  const { forecast } = job;
  return (
    <dl className="facts">
      {job.usd !== null && (
        <div>
          <dt>Cost</dt>
          <dd>
            <strong>{usd(job.usd)}</strong>
            {forecast && (
              <>
                , <span className="meta">forecast {usd(forecast.usd)}</span>
              </>
            )}
          </dd>
        </div>
      )}
      {job.seconds !== null && (
        <div>
          <dt>Time</dt>
          <dd>
            <strong>{duration(job.seconds)}</strong>
            {forecast && (
              <>
                ,{" "}
                <span className="meta">
                  forecast {duration(forecast.seconds)}
                </span>
              </>
            )}
          </dd>
        </div>
      )}
      {(model.settings ?? [])
        .filter((setting) => setting.id in job.settings)
        .map((setting) => (
          <div key={setting.id}>
            <dt>{setting.label}</dt>
            <dd>{getSettingText(setting, job.settings[setting.id])}</dd>
          </div>
        ))}
      {job.deleted_at && (
        <div>
          <dt>Deleted on</dt>
          <dd>{localTime(job.deleted_at)}</dd>
        </div>
      )}
      {status.signed_in && (
        <div>
          <dt>Whole app this month</dt>
          <dd>{usd(status.month_usd)}</dd>
        </div>
      )}
    </dl>
  );
}

function getSettingText(
  setting: NonNullable<Model["settings"]>[number],
  value: Job["settings"][string] | undefined,
) {
  if (setting.type === "switch") return value ? "Yes" : "No";
  if (setting.type === "number") return count(Number(value));
  return (
    setting.choices.find((choice) => choice.value === value)?.label ??
    String(value)
  );
}
