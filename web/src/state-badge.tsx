import type { Model } from "./api";

export function StateBadge({ state }: { state: Model["state"] }) {
  const label = { planned: "Planned", training: "Training", ready: "Ready" };
  return <span className={`badge badge-${state}`}>{label[state]}</span>;
}
