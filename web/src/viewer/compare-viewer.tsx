import { Toolbar } from "radix-ui";
import {
  type KeyboardEvent,
  type ReactNode,
  useEffect,
  useRef,
  useState,
} from "react";
import type { InputCamera } from "../api";
import { CompareScene, type Half, type Viewpoint } from "./compare-scene";

const viewpoints: { value: Viewpoint; label: string }[] = [
  { value: "front", label: "Front" },
  { value: "left", label: "Left" },
  { value: "right", label: "Right" },
  { value: "behind", label: "Behind" },
  { value: "above", label: "Above" },
];

export default function CompareViewer({
  urls,
  camera,
  notes,
}: {
  urls: Record<Half, string | null>;
  camera: InputCamera | undefined;
  notes: Partial<Record<Half, ReactNode>>;
}) {
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [scene, setScene] = useState<CompareScene>();
  const [isUnsupported, setUnsupported] = useState(false);
  const loadNotes = {
    before: useSplats(scene, "before", urls.before, camera),
    after: useSplats(scene, "after", urls.after, camera),
  };

  useEffect(() => {
    if (!canvas.current) return;
    let isClosed = false;
    const opening = CompareScene.open(canvas.current);
    opening.then(
      (opened) => {
        if (isClosed) opened.dispose();
        else setScene(opened);
      },
      () => setUnsupported(true),
    );
    return () => {
      isClosed = true;
    };
  }, []);

  useEffect(() => {
    if (!scene || !frame.current) return;
    const observer = new ResizeObserver(([entry]) => {
      if (!entry) return;
      scene.resize(
        Math.max(2, Math.floor(entry.contentRect.width)),
        Math.max(2, Math.floor(entry.contentRect.height)),
      );
    });
    observer.observe(frame.current);
    return () => {
      observer.disconnect();
      scene.dispose();
    };
  }, [scene]);

  const onKeyDown = (event: KeyboardEvent) => {
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    const moves: Record<string, () => void> = {
      ArrowLeft: () => scene?.turn(-0.15, 0),
      ArrowRight: () => scene?.turn(0.15, 0),
      ArrowUp: () => scene?.turn(0, 0.15),
      ArrowDown: () => scene?.turn(0, -0.15),
      "+": () => scene?.zoom(0.85),
      "=": () => scene?.zoom(0.85),
      "-": () => scene?.zoom(1 / 0.85),
    };
    const move = moves[event.key];
    if (!move) return;
    event.preventDefault();
    move();
  };

  return (
    <div className="viewer">
      <div className="viewer-frame" ref={frame}>
        {/* biome-ignore lint/a11y/noInteractiveElementToNoninteractiveRole: a screen reader has to pass the arrow keys on to the camera */}
        <canvas
          ref={canvas}
          role="application"
          aria-label="Before and after as 3D splats with one camera. Arrow keys turn the view, plus and minus zoom."
          tabIndex={0}
          onKeyDown={onKeyDown}
        />
        {(["before", "after"] as const).map((half) => (
          <div key={half} className={`half half-${half}`}>
            <p className="half-label">
              {half === "before" ? "Before" : "After"}
            </p>
            <div className="half-note">
              {isUnsupported
                ? "This browser cannot draw splats. Try another one."
                : (loadNotes[half] ?? (!urls[half] && notes[half]))}
            </div>
          </div>
        ))}
      </div>
      <Toolbar.Root className="viewpoints" aria-label="Camera">
        {viewpoints.map(({ value, label }) => (
          <Toolbar.Button
            key={value}
            className="viewpoint"
            aria-label={`Camera: ${label.toLowerCase()}`}
            onClick={() => scene?.lookFrom(value)}
          >
            {label}
          </Toolbar.Button>
        ))}
      </Toolbar.Root>
    </div>
  );
}

function useSplats(
  scene: CompareScene | undefined,
  half: Half,
  url: string | null,
  camera: InputCamera | undefined,
) {
  const [note, setNote] = useState<string>();
  const startCamera = useRef(camera);

  useEffect(() => {
    if (!url) return;
    setNote("Loading");
    if (!scene) return;
    const abort = new AbortController();
    scene
      .load(half, url, {
        camera: startCamera.current,
        onProgress: (fraction) =>
          setNote(`Loading ${Math.floor(fraction * 100)}%`),
        signal: abort.signal,
      })
      .then(
        () => setNote(undefined),
        () => {
          if (!abort.signal.aborted) setNote("This file could not be shown.");
        },
      );
    return () => abort.abort();
  }, [scene, half, url]);

  return url ? note : undefined;
}
