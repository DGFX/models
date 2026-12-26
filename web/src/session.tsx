import {
  createContext,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useState,
} from "react";
import { getModels, getStatus, type Model, type Status } from "./api";

type Session = {
  models: Model[];
  status: Status;
  updateStatus: () => Promise<void>;
};

const SessionContext = createContext<Session | null>(null);

export function useSession() {
  const session = useContext(SessionContext);
  if (!session) throw new Error("useSession needs a SessionProvider");
  return session;
}

export function SessionProvider({ children }: { children: ReactNode }) {
  const [models, setModels] = useState<Model[]>();
  const [status, setStatus] = useState<Status>();
  const [problem, setProblem] = useState<string>();

  const load = useCallback(async () => {
    setProblem(undefined);
    try {
      const [loadedModels, loadedStatus] = await Promise.all([
        getModels(),
        getStatus(),
      ]);
      setModels(loadedModels);
      setStatus(loadedStatus);
    } catch (error) {
      setProblem((error as Error).message);
    }
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  const updateStatus = useCallback(async () => {
    setStatus(await getStatus());
  }, []);

  if (problem) {
    return (
      <main className="grid page">
        <div className="message" role="alert">
          <p className="lead">{problem}</p>
          <button type="button" className="button" onClick={load}>
            Try again
          </button>
        </div>
      </main>
    );
  }
  if (!models || !status) {
    return (
      <main className="grid page">
        <p className="message lead" role="status">
          Loading the models
        </p>
      </main>
    );
  }
  return (
    <SessionContext value={{ models, status, updateStatus }}>
      {children}
    </SessionContext>
  );
}
