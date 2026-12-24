import { Progress } from "radix-ui";
import { lazy, Suspense, useEffect, useState } from "react";
import type { Job, Model } from "../api";
import { localTime, usd } from "../format";
import { FileNumbers, JobFacts } from "../job/job-facts";
import { JobForm } from "../job/job-form";
import { isActive, useJob, useJobs } from "../job/use-job";
import { Link, navigateTo, useAddress } from "../router";
import { useSession } from "../session";
import { StateBadge } from "../state-badge";

const CompareViewer = lazy(() => import("../viewer/compare-viewer"));

export function ModelPage({ model }: { model: Model }) {
  return (
    <>
      <title>{`${model.name} - DGFX models`}</title>
      <h1 className="model-title">{model.name}</h1>
      <p className="model-intro">{model.summary}</p>
      {model.job ? <JobArea model={model} /> : <NothingYet model={model} />}
      {Boolean(model.numbers?.length) && (
        <section className="measured">
          <h2 className="lead">Measured</h2>
          <dl className="facts">
            {model.numbers?.map(({ label, value }) => (
              <div key={label}>
                <dt>{label}</dt>
                <dd>{value}</dd>
              </div>
            ))}
          </dl>
        </section>
      )}
    </>
  );
}

function NothingYet({ model }: { model: Model }) {
  const { models } = useSession();
  const usable = models.find((candidate) => candidate.job);
  return (
    <div className="nothing-yet">
      <StateBadge state={model.state} />
      <p className="lead">
        {model.state === "training"
          ? "This model is in training."
          : "This model does not exist yet."}
      </p>
      <p>There is nothing to run here and no result to show.</p>
      {usable && (
        <Link href={`/${usable.id}`} className="button">
          Open {usable.name}
        </Link>
      )}
    </div>
  );
}

function JobArea({ model }: { model: Model }) {
  const { status, updateStatus } = useSession();
  const jobId = useAddress().searchParams.get("run");
  const [sampleId, setSampleId] = useState(model.samples?.[0]?.id);
  const opened = useJob(jobId);
  const { jobs, updateJobs } = useJobs(model.id, status.signed_in);
  const [isFirstLook, setFirstLook] = useState(true);

  const isEnded = Boolean(opened.job && !isActive(opened.job));
  const activeJob = jobs?.find(
    (job) => isActive(job) && !(isEnded && job.id === jobId),
  );
  const sample = model.samples?.find(({ id }) => id === sampleId);
  const shownJob = jobId ? opened.job : (sample?.job ?? undefined);
  const isLookingForRun = status.signed_in && isFirstLook && !jobId;

  useEffect(() => {
    if (!isFirstLook || !jobs) return;
    setFirstLook(false);
    const goingOn = jobs.find(isActive);
    if (goingOn && !jobId) {
      navigateTo(`/${model.id}?run=${goingOn.id}`, { isReplacing: true });
    }
  }, [isFirstLook, jobs, jobId, model.id]);

  useEffect(() => {
    if (!isEnded) return;
    updateJobs();
    updateStatus().catch(() => {});
  }, [isEnded, updateJobs, updateStatus]);

  const onSample = (id: string) => {
    setSampleId(id);
    if (jobId) navigateTo(`/${model.id}`, { isKeepingScroll: true });
  };
  const onStart = (job: Job) => {
    updateJobs();
    navigateTo(`/${model.id}?run=${job.id}`);
  };

  return (
    <>
      <div className="result">
        <Suspense fallback={<ViewerPlaceholder text="Loading the viewer" />}>
          {shownJob ? (
            <CompareViewer
              key={shownJob.id}
              urls={
                isLookingForRun
                  ? { before: null, after: null }
                  : {
                      before: shownJob.input.view_url,
                      after: shownJob.result?.view_url ?? null,
                    }
              }
              camera={shownJob.input.camera}
              notes={
                isLookingForRun
                  ? { before: "Loading", after: "Loading" }
                  : {
                      before: isActive(shownJob)
                        ? "Your file shows here when it has been read."
                        : "This file cannot be shown.",
                      after: (
                        <JobProgress job={shownJob} problem={opened.problem} />
                      ),
                    }
              }
            />
          ) : (
            <ViewerPlaceholder
              text={
                jobId
                  ? (opened.problem ?? "Loading the run")
                  : "There is no finished sample yet."
              }
            />
          )}
        </Suspense>
        {shownJob && (
          <>
            <FileNumbers job={shownJob} isOwn={Boolean(jobId)} />
            <JobFacts job={shownJob} model={model} />
          </>
        )}
        {!jobId && sample && (
          <p className="meta">
            Sample: {sample.name}.{" "}
            <a href={sample.credit_url}>{sample.credit}</a>
          </p>
        )}
      </div>

      <div className="panel">
        <dl className="facts origin">
          {model.baseline && (
            <div>
              <dt>Runs here</dt>
              <dd>
                <a href={model.baseline.url}>
                  <strong>{model.baseline.name}</strong>
                </a>
                <br />
                {model.baseline.text}
              </dd>
            </div>
          )}
          <div>
            <dt>Our model</dt>
            <dd>
              <StateBadge state={model.state} />
            </dd>
          </div>
        </dl>
        <JobForm
          model={model}
          sampleId={sampleId}
          onSample={onSample}
          openedJob={opened.job}
          activeJob={activeJob}
          onStart={onStart}
        />
      </div>

      {Boolean(jobs?.length) && (
        <section className="history">
          <h2 className="lead">Your runs</h2>
          <ul>
            {jobs?.map((job) => (
              <li key={job.id}>
                <Link
                  href={`/${model.id}?run=${job.id}`}
                  className="history-row"
                  aria-current={job.id === jobId ? "true" : undefined}
                >
                  <span className="file-name">{job.input.name}</span>
                  <span>{localTime(job.started_at)}</span>
                  <span>
                    {isActive(job)
                      ? "Going"
                      : job.state === "done"
                        ? "Done"
                        : "Stopped"}
                  </span>
                  <span>{job.usd === null ? "" : usd(job.usd)}</span>
                </Link>
              </li>
            ))}
          </ul>
        </section>
      )}
    </>
  );
}

function ViewerPlaceholder({ text }: { text: string }) {
  return (
    <div className="viewer">
      <div className="viewer-frame viewer-placeholder">
        <p role="status">{text}</p>
      </div>
    </div>
  );
}

function JobProgress({
  job,
  problem,
}: {
  job: Job;
  problem: string | undefined;
}) {
  if (job.state === "failed") {
    return (
      <div role="alert">
        <p className="lead">This run stopped.</p>
        <p>{job.error}</p>
      </div>
    );
  }
  const percent = Math.floor(job.progress * 100);
  return (
    <div className="job-progress">
      <p className="lead">{percent}%</p>
      <Progress.Root
        className="progress"
        value={percent}
        aria-label="Progress of this run"
      >
        <Progress.Indicator
          className="progress-done"
          style={{ width: `${percent}%` }}
        />
      </Progress.Root>
      <p role="status">{problem ?? job.step ?? "Starting"}</p>
      <p>You can close this page. The run goes on.</p>
    </div>
  );
}
