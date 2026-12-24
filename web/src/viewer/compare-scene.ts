import {
  CameraControls,
  createRenderer,
  GpuArrays,
  loadSplats,
  SplatCollection,
  SplatRenderer,
  type SplatView,
} from "@sparkjsdev/radix";
import {
  MathUtils,
  PerspectiveCamera,
  Scene,
  Spherical,
  Vector3,
  type WebGPURenderer,
} from "three/webgpu";
import type { InputCamera } from "../api";
import {
  getStartView,
  getViewFrom,
  type StartView,
  type Viewpoint,
  worldFromFile,
} from "./start-view";

export type Half = "before" | "after";
export type { Viewpoint };

export class CompareScene {
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(50);
  private readonly controls: CameraControls;
  private readonly splatRenderer: SplatRenderer;
  private readonly views: Record<Half, SplatView>;
  private viewOfBefore?: Promise<StartView | undefined>;
  private startView?: StartView;
  private size = { width: 2, height: 1 };
  private isRenderNeeded = true;

  static async open(canvas: HTMLCanvasElement) {
    const renderer = await createRenderer({ canvas, antialias: false });
    return new CompareScene(renderer, canvas);
  }

  private constructor(
    private readonly renderer: WebGPURenderer,
    private readonly canvas: HTMLCanvasElement,
  ) {
    this.controls = new CameraControls({
      canvas,
      object: this.camera,
      settings: { mode: "orbit", modeKey: "", moveSpeed: 0, lookSpeed: 0 },
    });

    this.splatRenderer = new SplatRenderer({
      renderer,
      objectParams: { blurAmount: 0, preBlurAmount: 0.3 },
      onInvalidate: () => this.requestRender(),
    });
    this.scene.add(this.splatRenderer);
    this.views = {
      before: this.splatRenderer.viewFor("before", {
        collection: SplatCollection.EMPTY,
      }),
      after: this.splatRenderer.viewFor("after", {
        collection: SplatCollection.EMPTY,
      }),
    };

    renderer.autoClear = false;
    renderer.setClearColor(0x000000, 1);
    renderer.setAnimationLoop(() => {
      const isCameraMoving = this.controls.update();
      if (!isCameraMoving && !this.isRenderNeeded) return;
      this.isRenderNeeded = false;
      this.render();
    });
  }

  resize(width: number, height: number) {
    this.size = { width, height };
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.renderer.setSize(width, height, false);
    const half = this.getHalfSize();
    this.camera.aspect = half.width / half.height;
    this.camera.updateProjectionMatrix();
    this.requestRender();
  }

  async load(
    half: Half,
    url: string,
    {
      camera,
      onProgress,
      signal,
    }: {
      camera?: InputCamera;
      onProgress: (fraction: number) => void;
      signal: AbortSignal;
    },
  ) {
    const loading = loadSplats(url, { sh: "packed", onProgress, signal });
    if (half === "before" && !camera && !this.startView) {
      this.viewOfBefore = loading
        .then((data) => getStartView(data, this.camera))
        .catch(() => undefined);
    }
    const data = await loading;
    const startView =
      this.startView ??
      (camera ? getNamedView(camera) : await this.viewOfBefore) ??
      getStartView(data, this.camera);
    signal.throwIfAborted();

    const splats = GpuArrays.fromData(this.renderer, data);
    this.views[half].collection = new SplatCollection([
      SplatCollection.arrays(splats, {
        matrixWorld: worldFromFile,
        release: () => splats.dispose(),
      }),
    ]);

    if (!this.startView) {
      this.startView = startView;
      this.setupCameraRange(startView);
      this.lookFrom("front");
    }
    this.requestRender();
  }

  lookFrom(viewpoint: Viewpoint) {
    if (!this.startView) return;
    const { target, orbits } = this.startView;
    this.placeCamera(target, orbits[viewpoint]);
  }

  turn(yaw: number, pitch: number) {
    const target = this.controls.getTarget();
    const orbit = new Spherical().setFromVector3(
      this.camera.position.clone().sub(target),
    );
    orbit.theta += yaw;
    orbit.phi = MathUtils.clamp(orbit.phi - pitch, 0.05, Math.PI - 0.05);
    this.placeCamera(target, orbit);
  }

  zoom(factor: number) {
    const target = this.controls.getTarget();
    const { minDistance, maxDistance } = this.controls.settings;
    const orbit = new Spherical().setFromVector3(
      this.camera.position.clone().sub(target),
    );
    orbit.radius = MathUtils.clamp(
      orbit.radius * factor,
      minDistance,
      maxDistance,
    );
    this.placeCamera(target, orbit);
  }

  async dispose() {
    this.renderer.setAnimationLoop(null);
    this.controls.dispose();
    this.scene.remove(this.splatRenderer);
    this.splatRenderer.dispose();
    await this.renderer.dispose();
    if (this.canvas.isConnected) return;
    this.canvas
      .getContext("webgl2")
      ?.getExtension("WEBGL_lose_context")
      ?.loseContext();
  }

  private requestRender() {
    this.isRenderNeeded = true;
  }

  private placeCamera(target: Vector3, orbit: Spherical) {
    this.camera.position.setFromSpherical(orbit).add(target);
    this.controls.lookAt(target);
    this.requestRender();
  }

  private setupCameraRange({ orbits }: StartView) {
    const distance = orbits.front.radius;
    const nearest = Math.min(
      ...Object.values(orbits).map(({ radius }) => radius),
    );
    this.camera.near = nearest / 100;
    this.camera.far = distance * 1000;
    this.camera.updateProjectionMatrix();
    this.controls.set({
      minDistance: nearest / 50,
      maxDistance: distance * 20,
    });
  }

  private getHalfSize() {
    const { width, height } = this.size;
    return width > height
      ? { width: Math.floor(width / 2), height }
      : { width, height: Math.floor(height / 2) };
  }

  private render() {
    const { width, height } = this.size;
    const half = this.getHalfSize();
    const corners = {
      before: { x: 0, y: 0 },
      after: { x: width - half.width, y: height - half.height },
    };

    this.renderer.setScissorTest(false);
    this.renderer.clear();
    this.renderer.setScissorTest(true);
    for (const name of ["before", "after"] as const) {
      const { x, y } = corners[name];
      this.splatRenderer.view = this.views[name];
      this.renderer.setViewport(x, y, half.width, half.height);
      this.renderer.setScissor(x, y, half.width, half.height);
      this.renderer.render(this.scene, this.camera);
    }
  }
}

function getNamedView({ position, target }: InputCamera) {
  return getViewFrom(
    new Vector3(...position).applyMatrix4(worldFromFile),
    new Vector3(...target).applyMatrix4(worldFromFile),
  );
}
