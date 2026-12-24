import {
  type ArrayData,
  CameraControls,
  createRenderer,
  GpuArrays,
  loadSplats,
  SplatCollection,
  SplatRenderer,
  Splats,
  type SplatView,
} from "@sparkjsdev/radix";
import {
  MathUtils,
  Matrix4,
  PerspectiveCamera,
  Scene,
  Spherical,
  Vector3,
  type WebGPURenderer,
} from "three/webgpu";
import type { InputCamera } from "../api";

export type Half = "before" | "after";
export type Viewpoint = "front" | "left" | "right" | "behind" | "above";

type StartView = { position: Vector3; target: Vector3 };

const worldFromFile = new Matrix4().makeRotationX(Math.PI);

export class CompareScene {
  private readonly scene = new Scene();
  private readonly camera = new PerspectiveCamera(50);
  private readonly controls: CameraControls;
  private readonly splatRenderer: SplatRenderer;
  private readonly views: Record<Half, SplatView>;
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
    const data = await loadSplats(url, { sh: "packed", onProgress, signal });
    signal.throwIfAborted();

    const splats = GpuArrays.fromData(this.renderer, data);
    this.views[half].collection = new SplatCollection([
      SplatCollection.arrays(splats, {
        matrixWorld: worldFromFile,
        release: () => splats.dispose(),
      }),
    ]);

    if (!this.startView) {
      this.startView = camera
        ? {
            position: new Vector3(...camera.position),
            target: new Vector3(...camera.target),
          }
        : getStartView(data, this.camera);
      this.startView.position.applyMatrix4(worldFromFile);
      this.startView.target.applyMatrix4(worldFromFile);
      this.setupCameraRange(this.startView);
      this.lookFrom("front");
    }
    this.requestRender();
  }

  lookFrom(viewpoint: Viewpoint) {
    if (!this.startView) return;
    const { position, target } = this.startView;
    const orbit = new Spherical().setFromVector3(position.clone().sub(target));
    if (viewpoint === "left") orbit.theta -= Math.PI / 2;
    if (viewpoint === "right") orbit.theta += Math.PI / 2;
    if (viewpoint === "behind") orbit.theta += Math.PI;
    if (viewpoint === "above") orbit.phi = 0.15;
    this.placeCamera(target, orbit);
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

  private setupCameraRange({ position, target }: StartView) {
    const distance = position.distanceTo(target);
    this.camera.near = distance / 100;
    this.camera.far = distance * 1000;
    this.camera.updateProjectionMatrix();
    this.controls.set({
      minDistance: distance / 50,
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

function getStartView(data: ArrayData, camera: PerspectiveCamera): StartView {
  const { bundle } = Splats.get(data);
  const stride = Math.max(1, Math.floor(data.count / 20_000));
  const centers = Array.from(
    { length: Math.ceil(data.count / stride) },
    (_, index) => Splats.loadCenter(bundle, index * stride, new Vector3()),
  );
  const columns = (["x", "y", "z"] as const).map((axis) =>
    centers.map((center) => center[axis]).sort((a, b) => a - b),
  );

  const getPoint = (fraction: number) => {
    const [x, y, z] = columns.map(
      (column) => column[Math.floor((column.length - 1) * fraction)] ?? 0,
    );
    return new Vector3(x, y, z);
  };
  const middle = getPoint(0.5);
  const isSeenFromOrigin =
    getPoint(0.02).z > 0 && Math.hypot(middle.x, middle.y) < middle.z / 2;
  if (isSeenFromOrigin) {
    return { position: new Vector3(), target: new Vector3(0, 0, middle.z) };
  }

  const low = getPoint(0.05);
  const high = getPoint(0.95);
  const target = low.clone().add(high).divideScalar(2);
  const halfBox = high.clone().sub(low).divideScalar(2);
  const slope = Math.tan(MathUtils.degToRad(camera.fov / 2));
  const distance =
    halfBox.z + Math.max(halfBox.y, halfBox.x / camera.aspect) / slope;
  return {
    position: target.clone().add(new Vector3(0, 0, -distance)),
    target,
  };
}
