import type { Model } from "../api";
import { Link } from "../router";
import { useSession } from "../session";
import { StateBadge } from "../state-badge";

export function StartPage() {
  const { models } = useSession();
  const readyCount = models.filter((model) => model.state === "ready").length;
  const usable = models.find((model) => model.job);
  return (
    <>
      <title>DGFX models</title>
      <h1>Models</h1>
      <div className="intro">
        <p className="lead">
          Try our models for Gaussian splats with your own file.
        </p>
        <p>
          {readyCount} of {models.length} are ready.
        </p>
        {usable && (
          <Link href={`/${usable.id}`} className="button button-main">
            Open {usable.name}
          </Link>
        )}
      </div>
      <ul className="models">
        {models.map((model) => (
          <ModelRow key={model.id} model={model} />
        ))}
      </ul>
    </>
  );
}

function ModelRow({ model }: { model: Model }) {
  return (
    <li>
      <Link href={`/${model.id}`} className="model-row">
        <h2 className="lead">{model.name}</h2>
        <p className="model-summary">{model.summary}</p>
        <p className="model-state">
          <StateBadge state={model.state} />
          {Boolean(model.job && model.baseline) && (
            <strong>A public baseline runs here today</strong>
          )}
        </p>
      </Link>
    </li>
  );
}
