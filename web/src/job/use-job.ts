import { useCallback, useEffect, useState } from "react";
import { ApiError, getJob, getJobs, type Job } from "../api";

export function isActive(job: Job) {
  return job.state === "queued" || job.state === "running";
}

export function useJob(id: string | null) {
  const [job, setJob] = useState<Job>();
  const [problem, setProblem] = useState<string>();

  useEffect(() => {
    setProblem(undefined);
    if (!id) return;
    const abort = new AbortController();
    let nextPoll: ReturnType<typeof setTimeout>;

    const poll = async () => {
      try {
        const latest = await getJob(id, abort.signal);
        setJob(latest);
        setProblem(undefined);
        if (isActive(latest)) nextPoll = setTimeout(poll, 2000);
      } catch (error) {
        if (abort.signal.aborted) return;
        setProblem((error as Error).message);
        const isRefused =
          error instanceof ApiError &&
          error.status >= 400 &&
          error.status < 500;
        if (!isRefused) nextPoll = setTimeout(poll, 4000);
      }
    };
    poll();

    return () => {
      abort.abort();
      clearTimeout(nextPoll);
    };
  }, [id]);

  return { job: job?.id === id ? job : undefined, problem };
}

export function useJobs(model: string, isSignedIn: boolean) {
  const [jobs, setJobs] = useState<Job[]>();

  const updateJobs = useCallback(async () => {
    if (!isSignedIn) return;
    try {
      setJobs(await getJobs(model));
    } catch {
      setJobs((known) => [...(known ?? [])]);
    }
  }, [model, isSignedIn]);

  useEffect(() => {
    updateJobs();
  }, [updateJobs]);

  useEffect(() => {
    if (!jobs?.some(isActive)) return;
    const nextPoll = setTimeout(updateJobs, 5000);
    return () => clearTimeout(nextPoll);
  }, [jobs, updateJobs]);

  return { jobs, updateJobs };
}
