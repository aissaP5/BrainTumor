import { type ComponentRef, Suspense, useEffect, useMemo, useRef, useState } from "react";
import { Canvas, useFrame, useThree } from "@react-three/fiber";
import { Environment, Html, Lightformer, Line, OrbitControls, useGLTF, useProgress } from "@react-three/drei";
import * as THREE from "three";
import {
  Camera,
  Crosshair,
  Eye,
  EyeOff,
  Loader2,
  MapPin,
  RotateCcw,
  Box,
} from "lucide-react";
import { toPngDataUrl } from "../api";
import type {
  AnatomyAnnotation3D,
  BrainCameraPreset,
  BrainLayerId,
  PlaneClass,
  ProjectionQuality,
} from "../types";
import { ErrorBoundary } from "./ErrorBoundary";

const MODEL_URL = "/api/brain-model";
const BRAIN_SCALE = 10;
const BRAIN_OFFSET_Y = 0.066;

const VASCULAR_SET = new Set<string>([
  "SM_PiaArteries_L.001",
  "SM_PiaArteries_R.001",
  "SM_PiaMCA_L.001",
  "SM_PiaMCA_R.001",
  "SM_PiaVeins_L.001",
  "SM_PiaVeins_R.001",
]);

interface StaticLandmark {
  id: string;
  label: string;
  position: [number, number, number];
  role: string;
}

const STATIC_LANDMARKS: StaticLandmark[] = [
  {
    id: "frontal",
    label: "Lobe frontal",
    position: [0.0, 0.026, 0.068],
    role: "Fonctions exécutives, motricité volontaire et parole (aire de Broca à gauche).",
  },
  {
    id: "parietal",
    label: "Lobe pariétal",
    position: [0.0, 0.052, -0.015],
    role: "Intégration somatosensorielle, schéma corporel et orientation spatiale.",
  },
  {
    id: "temporal",
    label: "Lobe temporal",
    position: [0.058, -0.006, 0.002],
    role: "Mémoire épisodique (hippocampe), audition et compréhension du langage.",
  },
  {
    id: "occipital",
    label: "Lobe occipital",
    position: [0.0, 0.006, -0.078],
    role: "Traitement cortical primaire et associatif de la vision.",
  },
  {
    id: "cerebellum",
    label: "Cervelet",
    position: [0.0, -0.036, -0.056],
    role: "Coordination motrice fine, équilibre postural et apprentissage moteur.",
  },
  {
    id: "brainstem",
    label: "Tronc cérébral",
    position: [0.0, -0.056, -0.006],
    role: "Faisceaux moteurs/sensitifs et fonctions vitales autonomes.",
  },
  {
    id: "pituitary",
    label: "Région hypophysaire",
    position: [0.0, -0.024, 0.015],
    role: "Carrefour endocrinien central, immédiatement sous le chiasma optique.",
  },
];

function localMetersToWorld(pos: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(
    pos[0] * BRAIN_SCALE,
    pos[1] * BRAIN_SCALE + BRAIN_OFFSET_Y,
    pos[2] * BRAIN_SCALE
  );
}

function resolveLayerGroup(mesh: THREE.Mesh): BrainLayerId | null {
  const candidates = [mesh.name, mesh.parent?.name ?? ""];
  for (const name of candidates) {
    if (name === "SM_Cerebrum_L.001") return "cerebrumL";
    if (name === "SM_Cerebrum_R.001") return "cerebrumR";
    if (name === "SM_Cerebellum.001") return "cerebellum";
    if (name === "SM_Brainstem.001") return "brainstem";
    if (VASCULAR_SET.has(name)) return "vascular";
  }
  return null;
}

interface LayerState {
  visible: boolean;
  opacity: number;
}

type LayersMap = Record<BrainLayerId, LayerState>;

const INITIAL_LAYERS: LayersMap = {
  cerebrumL: { visible: true, opacity: 0.92 },
  cerebrumR: { visible: true, opacity: 0.92 },
  cerebellum: { visible: true, opacity: 1.0 },
  brainstem: { visible: true, opacity: 1.0 },
  vascular: { visible: true, opacity: 1.0 },
  slicePlane: { visible: true, opacity: 0.42 },
  landmarks: { visible: false, opacity: 1.0 },
};

function GLBBrainMesh({ layers }: { layers: LayersMap }) {
  const gltf = useGLTF(MODEL_URL);

  const meshBindings = useMemo(() => {
    const bindings: Array<{
      mesh: THREE.Mesh;
      layer: BrainLayerId | null;
      material: THREE.MeshStandardMaterial | THREE.MeshPhysicalMaterial;
      baseClearcoat: number;
      baseClearcoatRoughness: number;
      baseOpacity: number;
    }> = [];

    gltf.scene.traverse((obj) => {
      if (!(obj instanceof THREE.Mesh)) return;
      const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
      if (!(origMat instanceof THREE.MeshStandardMaterial)) return;

      const cloned = origMat.clone();
      const hasVertexColors = Boolean(obj.geometry.attributes.color);
      cloned.vertexColors = hasVertexColors;
      cloned.side = THREE.DoubleSide;

      const isPhysical = cloned instanceof THREE.MeshPhysicalMaterial;
      const baseClearcoat = isPhysical ? cloned.clearcoat : 0;
      const baseClearcoatRoughness = isPhysical ? cloned.clearcoatRoughness : 0.4;
      const baseOpacity = origMat.opacity ?? 1;

      obj.material = cloned;
      bindings.push({
        mesh: obj,
        layer: resolveLayerGroup(obj),
        material: cloned,
        baseClearcoat,
        baseClearcoatRoughness,
        baseOpacity,
      });
    });

    return bindings;
  }, [gltf.scene]);

  useEffect(() => {
    return () => {
      for (const item of meshBindings) {
        item.material.dispose();
      }
    };
  }, [meshBindings]);

  useEffect(() => {
    for (const item of meshBindings) {
      if (!item.layer) continue;
      const state = layers[item.layer];
      item.mesh.visible = state.visible;

      const targetOpacity = item.layer === "vascular" ? item.baseOpacity : state.opacity;
      const wantsTransparent = targetOpacity < 0.99;
      const prevTransparent = item.material.transparent;

      item.material.opacity = targetOpacity;
      item.material.transparent = wantsTransparent;
      item.material.depthWrite = !wantsTransparent;
      item.mesh.renderOrder = wantsTransparent ? 2 : 0;

      if (item.material instanceof THREE.MeshPhysicalMaterial) {
        item.material.clearcoat = wantsTransparent ? item.baseClearcoat * 0.4 : item.baseClearcoat;
        item.material.clearcoatRoughness = item.baseClearcoatRoughness;
      }
      if (prevTransparent !== wantsTransparent) {
        item.material.needsUpdate = true;
      }
    }
  }, [layers, meshBindings]);

  return <primitive object={gltf.scene} />;
}

function TumorMarker({
  position,
  radius,
  label,
  projectionQuality,
  planeUnknown,
  reducedMotion,
}: {
  position: [number, number, number];
  radius: number;
  label?: string;
  projectionQuality: ProjectionQuality;
  planeUnknown: boolean;
  reducedMotion: boolean;
}) {
  const haloRef = useRef<THREE.Mesh | null>(null);
  const ringARef = useRef<THREE.Mesh | null>(null);
  const ringBRef = useRef<THREE.Mesh | null>(null);
  const coreRef = useRef<THREE.Mesh | null>(null);

  const isUnet = projectionQuality === "unet_estimated" && !planeUnknown;
  const isGradcam = projectionQuality === "gradcam_approx" && !planeUnknown;
  const isUncertain = projectionQuality === "uncertain_anchor" || planeUnknown;

  const coreColor = isUnet ? "#e61f38" : isGradcam ? "#d97706" : "#64748b";
  const edgeColor = isUnet ? "#ffd166" : isGradcam ? "#fde68a" : "#cbd5e1";
  const haloColor = isUnet ? "#ff4d5a" : isGradcam ? "#f59e0b" : "#94a3b8";

  // Géométrie organique lobulée déterministe (zéro texture externe)
  const organicGeo = useMemo(() => {
    const geo = new THREE.IcosahedronGeometry(radius, 4);
    const pos = geo.attributes.position as THREE.BufferAttribute;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      const n = v.clone().normalize();
      const bump =
        1.0 +
        0.13 * Math.sin(n.x * 5.2 + n.y * 3.7) * Math.cos(n.z * 4.6) +
        0.07 * Math.sin(n.y * 8.1 - n.z * 6.3);
      v.multiplyScalar(bump);
      pos.setXYZ(i, v.x, v.y, v.z);
    }
    geo.computeVertexNormals();
    return geo;
  }, [radius]);

  // Contour Fresnel lumineux visible à travers le cortex (adapté à la fiabilité)
  const rimMaterial = useMemo(
    () =>
      new THREE.ShaderMaterial({
        uniforms: {
          uColor: { value: new THREE.Color(coreColor) },
          uEdgeColor: { value: new THREE.Color(edgeColor) },
        },
        vertexShader: `
          varying vec3 vNormal;
          varying vec3 vViewDir;
          void main() {
            vec4 mvPosition = modelViewMatrix * vec4(position, 1.0);
            vNormal = normalize(normalMatrix * normal);
            vViewDir = normalize(-mvPosition.xyz);
            gl_Position = projectionMatrix * mvPosition;
          }
        `,
        fragmentShader: `
          uniform vec3 uColor;
          uniform vec3 uEdgeColor;
          varying vec3 vNormal;
          varying vec3 vViewDir;
          void main() {
            float fresnel = pow(1.0 - abs(dot(vNormal, vViewDir)), 2.2);
            vec3 col = mix(uColor, uEdgeColor, fresnel * 0.8);
            float alpha = 0.24 + fresnel * 0.62;
            gl_FragColor = vec4(col, alpha);
          }
        `,
        transparent: true,
        depthTest: false,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      }),
    [coreColor, edgeColor]
  );

  // Petits axes orthogonaux 3D de ciblage
  const axisTick = radius * 1.9;
  const radiusMm = Math.round(radius * 1000);
  const pinText = isUncertain
    ? planeUnknown
      ? "Ancrage incertain · plan inconnu"
      : "Ancrage incertain (sans masque)"
    : isGradcam
      ? `Approx. Grad-CAM · ~${radiusMm} mm`
      : label
        ? `${label} (U-Net 2D) · ~${radiusMm} mm`
        : `Zone estimée (U-Net 2D) · ~${radiusMm} mm`;

  useEffect(() => {
    return () => {
      organicGeo.dispose();
      rimMaterial.dispose();
    };
  }, [organicGeo, rimMaterial]);

  useFrame(({ clock }) => {
    if (reducedMotion) return;
    const t = clock.getElapsedTime();
    if (haloRef.current) {
      const s = (isUncertain ? 1.55 : 1.42) + Math.sin(t * 2.4) * 0.14;
      haloRef.current.scale.setScalar(s);
    }
    if (coreRef.current && !isUncertain) {
      const pulse = 1.0 + Math.sin(t * 2.6) * 0.035;
      coreRef.current.scale.setScalar(pulse);
    }
    if (ringARef.current) {
      ringARef.current.rotation.z = t * 0.45;
      ringARef.current.rotation.x = Math.PI / 2 + Math.sin(t * 0.7) * 0.22;
    }
    if (ringBRef.current) {
      ringBRef.current.rotation.y = -t * 0.35;
      ringBRef.current.rotation.z = Math.cos(t * 0.6) * 0.2;
    }
  });

  // Pour un ancrage incertain, aucun volume plein trompeur n'est affiché.
  if (isUncertain) {
    return (
      <group position={position}>
        <mesh ref={ringARef} rotation={[Math.PI / 2, 0, 0]} renderOrder={13}>
          <torusGeometry args={[radius * 1.65, radius * 0.055, 14, 64]} />
          <meshBasicMaterial
            color="#94a3b8"
            transparent
            opacity={0.78}
            depthTest={false}
            depthWrite={false}
          />
        </mesh>
        <mesh ref={haloRef} renderOrder={9} scale={1.55}>
          <sphereGeometry args={[radius, 18, 18]} />
          <meshBasicMaterial
            color="#94a3b8"
            wireframe
            transparent
            opacity={0.34}
            depthTest={false}
            depthWrite={false}
          />
        </mesh>
        <Html position={[0, radius * 2.25, 0]} center zIndexRange={[12, 0]} style={{ pointerEvents: "none" }}>
          <div className="pin-tumor pin-tumor-uncertain">
            <span className="pin-tumor-dot" aria-hidden="true" />
            <span>{pinText}</span>
          </div>
        </Html>
      </group>
    );
  }

  return (
    <group position={position}>
      {/* Lumière locale interne : éclaire les sillons voisins selon la fiabilité */}
      <pointLight color={haloColor} intensity={isUnet ? 2.6 : 1.5} distance={0.75} decay={2} />

      {/* Cœur organique : plein (U-Net estimé) ou filaire translucide (approx. Grad-CAM) */}
      {isUnet ? (
        <mesh ref={coreRef} geometry={organicGeo} renderOrder={10}>
          <meshPhysicalMaterial
            color="#e61f38"
            emissive="#ff2a44"
            emissiveIntensity={1.15}
            roughness={0.28}
            metalness={0.05}
            clearcoat={0.7}
            clearcoatRoughness={0.22}
          />
        </mesh>
      ) : (
        <mesh ref={coreRef} geometry={organicGeo} renderOrder={10}>
          <meshBasicMaterial
            color="#f59e0b"
            wireframe
            transparent
            opacity={0.72}
            depthTest={false}
            depthWrite={false}
          />
        </mesh>
      )}

      {/* Couche Fresnel rayons X : reste lisible même à travers le cortex */}
      <mesh geometry={organicGeo} material={rimMaterial} renderOrder={12} scale={1.08} />

      {/* Marge d'œdème ou d'incertitude pulsée */}
      <mesh ref={haloRef} renderOrder={9} scale={1.42}>
        <sphereGeometry args={[radius, 28, 28]} />
        <meshBasicMaterial
          color={haloColor}
          transparent
          opacity={isUnet ? 0.18 : 0.14}
          depthTest={false}
          depthWrite={false}
          blending={THREE.AdditiveBlending}
        />
      </mesh>

      {/* Double anneau de réticule chirurgical */}
      <mesh ref={ringARef} rotation={[Math.PI / 2, 0, 0]} renderOrder={13}>
        <torusGeometry args={[radius * 1.55, radius * 0.055, 14, 64]} />
        <meshBasicMaterial
          color={edgeColor}
          transparent
          opacity={0.92}
          depthTest={false}
          depthWrite={false}
        />
      </mesh>
      <mesh ref={ringBRef} rotation={[0, Math.PI / 4, 0]} renderOrder={13}>
        <torusGeometry args={[radius * 1.78, radius * 0.038, 12, 64]} />
        <meshBasicMaterial
          color={haloColor}
          transparent
          opacity={0.75}
          depthTest={false}
          depthWrite={false}
        />
      </mesh>

      {/* Graduations 3D orthogonales */}
      <Line
        points={[[-axisTick, 0, 0], [axisTick, 0, 0]]}
        color={edgeColor}
        lineWidth={1.25}
        transparent
        opacity={0.7}
        depthTest={false}
      />
      <Line
        points={[[0, -axisTick, 0], [0, axisTick, 0]]}
        color={edgeColor}
        lineWidth={1.25}
        transparent
        opacity={0.7}
        depthTest={false}
      />
      <Line
        points={[[0, 0, -axisTick], [0, 0, axisTick]]}
        color={edgeColor}
        lineWidth={1.25}
        transparent
        opacity={0.7}
        depthTest={false}
      />

      {/* Étiquette cible haute visibilité (sans distanceFactor) */}
      <Html position={[0, radius * 2.25, 0]} center zIndexRange={[12, 0]} style={{ pointerEvents: "none" }}>
        <div className={`pin-tumor ${isGradcam ? "pin-tumor-approx" : ""}`}>
          <span className="pin-tumor-dot" aria-hidden="true" />
          <span>{pinText}</span>
        </div>
      </Html>
    </group>
  );
}

function SlicePlaneOverlay({
  plane,
  position,
  croppedImageB64,
  opacity,
  visible,
}: {
  plane: PlaneClass;
  position: [number, number, number];
  croppedImageB64: string | null;
  opacity: number;
  visible: boolean;
}) {
  const [texture, setTexture] = useState<THREE.CanvasTexture | null>(null);

  useEffect(() => {
    if (!croppedImageB64) {
      setTexture(null);
      return;
    }

    let cancelled = false;
    let createdTex: THREE.CanvasTexture | null = null;
    const img = new Image();
    img.onload = () => {
      if (cancelled) return;
      const canvas = document.createElement("canvas");
      canvas.width = 256;
      canvas.height = 256;
      const ctx = canvas.getContext("2d");
      if (!ctx) return;

      ctx.fillStyle = "#0b1422";
      ctx.fillRect(0, 0, 256, 256);
      ctx.drawImage(img, 0, 0, 256, 256);
      ctx.strokeStyle = "rgba(45, 212, 191, 0.85)";
      ctx.lineWidth = 4;
      ctx.strokeRect(2, 2, 252, 252);

      const tex = new THREE.CanvasTexture(canvas);
      tex.colorSpace = THREE.SRGBColorSpace;
      // En coupe axiale (rotateX -90°), flipY=false place le haut de l'image vers +Z (antérieur).
      tex.flipY = plane !== "axial";
      tex.needsUpdate = true;
      createdTex = tex;
      setTexture(tex);
    };
    img.src = toPngDataUrl(croppedImageB64);

    return () => {
      cancelled = true;
      if (createdTex) {
        createdTex.dispose();
      }
    };
  }, [croppedImageB64, plane]);

  if (!visible || plane === "unknown") return null;

  const transform: {
    pos: [number, number, number];
    rot: [number, number, number];
    size: [number, number];
  } = (() => {
    if (plane === "axial") {
      return {
        pos: [0.001, position[1], 0],
        rot: [-Math.PI / 2, 0, 0],
        size: [0.165, 0.195],
      };
    }
    if (plane === "coronal") {
      return {
        pos: [0.001, -0.004, position[2]],
        rot: [0, 0, 0],
        size: [0.162, 0.155],
      };
    }
    return {
      pos: [position[0], -0.004, 0],
      rot: [0, Math.PI / 2, 0],
      size: [0.195, 0.155],
    };
  })();

  return (
    <group position={transform.pos} rotation={transform.rot}>
      <mesh renderOrder={5}>
        <planeGeometry args={transform.size} />
        <meshBasicMaterial
          color={texture ? "#ffffff" : "#0d7377"}
          map={texture ?? undefined}
          transparent
          opacity={texture ? Math.min(0.68, opacity) : 0.22}
          side={THREE.DoubleSide}
          depthWrite={false}
        />
      </mesh>
      <Html
        position={[transform.size[0] * 0.42, transform.size[1] * 0.46, 0]}
        center={false}
        zIndexRange={[5, 0]}
        style={{ pointerEvents: "none" }}
      >
        <div className="pin-slice-label">Projection illustrative</div>
      </Html>
    </group>
  );
}

interface CameraGoal {
  position: THREE.Vector3;
  target: THREE.Vector3;
}

function CameraController({
  goal,
  onGoalComplete,
}: {
  goal: CameraGoal | null;
  onGoalComplete: () => void;
}) {
  const { camera } = useThree();
  const controlsRef = useRef<ComponentRef<typeof OrbitControls> | null>(null);
  const activeGoalRef = useRef<CameraGoal | null>(null);

  useEffect(() => {
    activeGoalRef.current = goal;
  }, [goal]);

  useFrame((_state, delta) => {
    const active = activeGoalRef.current;
    const controls = controlsRef.current;
    if (!active || !controls) return;

    const step = 1 - Math.exp(-Math.min(delta, 0.05) * 7.0);
    camera.position.lerp(active.position, step);
    controls.target.lerp(active.target, step);
    controls.update();

    if (
      camera.position.distanceTo(active.position) < 0.02 &&
      controls.target.distanceTo(active.target) < 0.02
    ) {
      camera.position.copy(active.position);
      controls.target.copy(active.target);
      controls.update();
      activeGoalRef.current = null;
      onGoalComplete();
    }
  });

  return (
    <OrbitControls
      ref={controlsRef}
      makeDefault
      enableDamping
      dampingFactor={0.07}
      minDistance={0.75}
      maxDistance={6.2}
      onStart={() => {
        if (activeGoalRef.current) {
          activeGoalRef.current = null;
          onGoalComplete();
        }
      }}
    />
  );
}

function SceneLoader() {
  const { progress } = useProgress();
  return (
    <Html center>
      <div className="scene-loader-pill">
        <Loader2 size={16} className="spin" aria-hidden="true" />
        <span className="tabular">Chargement du maillage 3D… {Math.round(progress)} %</span>
      </div>
    </Html>
  );
}

interface Brain3DViewerProps {
  brainGlbAvailable: boolean;
  annotation: AnatomyAnnotation3D | null;
  plane: PlaneClass;
  croppedImageB64: string | null;
  selectedStructureIndex: number | null;
  onSelectStructure: (index: number | null) => void;
  focusRequest: { position: [number, number, number]; nonce: number } | null;
  compact?: boolean;
}

export function Brain3DViewer({
  brainGlbAvailable,
  annotation,
  plane,
  croppedImageB64,
  selectedStructureIndex,
  onSelectStructure,
  focusRequest,
  compact = false,
}: Brain3DViewerProps) {
  const [layers, setLayers] = useState<LayersMap>(INITIAL_LAYERS);
  const [cameraGoal, setCameraGoal] = useState<CameraGoal | null>(null);
  const [contextLost, setContextLost] = useState(false);
  const [activeStaticLandmark, setActiveStaticLandmark] = useState<StaticLandmark | null>(null);
  const [controlsOpen, setControlsOpen] = useState(!compact);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [retryKey, setRetryKey] = useState(0);

  useEffect(() => {
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    setReducedMotion(mq.matches);
    const handler = (event: MediaQueryListEvent) => setReducedMotion(event.matches);
    mq.addEventListener("change", handler);
    return () => mq.removeEventListener("change", handler);
  }, []);

  const hasTumor = Boolean(annotation?.has_tumor);
  const planeUnknown = plane === "unknown";
  const projectionQuality: ProjectionQuality = annotation?.projection_quality ?? "none";
  const tumorPos: [number, number, number] = annotation?.position_3d_meters ?? [0, -0.0066, 0];
  const tumorRadius = annotation?.radius_meters ?? 0.012;

  const applyPreset = (preset: BrainCameraPreset) => {
    const origin = new THREE.Vector3(0, 0, 0);
    if (preset === "face") {
      setCameraGoal({ position: new THREE.Vector3(0, 0.15, 3.15), target: origin });
      return;
    }
    if (preset === "right") {
      setCameraGoal({ position: new THREE.Vector3(-3.15, 0.15, 0), target: origin });
      return;
    }
    if (preset === "left") {
      setCameraGoal({ position: new THREE.Vector3(3.15, 0.15, 0), target: origin });
      return;
    }
    if (preset === "top") {
      setCameraGoal({ position: new THREE.Vector3(0, 3.1, -0.35), target: origin });
      return;
    }
    if (preset === "back") {
      setCameraGoal({ position: new THREE.Vector3(0, 0.15, -3.15), target: origin });
      return;
    }
    if (preset === "tumor" && hasTumor) {
      const worldTarget = localMetersToWorld(tumorPos);
      const dir = new THREE.Vector3(
        tumorPos[0] >= 0 ? 0.72 : -0.72,
        0.42,
        tumorPos[2] >= 0 ? 0.75 : -0.65
      ).normalize();
      setCameraGoal({
        position: worldTarget.clone().addScaledVector(dir, 1.35),
        target: worldTarget,
      });
      return;
    }
    setCameraGoal({ position: new THREE.Vector3(2.05, 0.85, 2.35), target: origin });
  };

  useEffect(() => {
    if (!focusRequest) return;
    const worldTarget = localMetersToWorld(focusRequest.position);
    const dir = new THREE.Vector3(
      focusRequest.position[0] >= 0 ? 0.65 : -0.65,
      0.48,
      focusRequest.position[2] >= 0 ? 0.72 : -0.58
    ).normalize();
    setCameraGoal({
      position: worldTarget.clone().addScaledVector(dir, 1.45),
      target: worldTarget,
    });
  }, [focusRequest]);

  // Transparence douce du cortex lorsqu'une tumeur est localisée pour faciliter la lecture.
  useEffect(() => {
    if (!hasTumor) return;
    setLayers((prev) => ({
      ...prev,
      cerebrumL: {
        ...prev.cerebrumL,
        opacity:
          annotation?.target_mesh_node === "SM_Cerebrum_L.001"
            ? Math.min(prev.cerebrumL.opacity, 0.36)
            : Math.min(prev.cerebrumL.opacity, 0.72),
      },
      cerebrumR: {
        ...prev.cerebrumR,
        opacity:
          annotation?.target_mesh_node === "SM_Cerebrum_R.001"
            ? Math.min(prev.cerebrumR.opacity, 0.36)
            : Math.min(prev.cerebrumR.opacity, 0.72),
      },
    }));
  }, [hasTumor, annotation?.target_mesh_node, annotation?.position_3d_meters]);

  const toggleLayer = (id: BrainLayerId) => {
    setLayers((prev) => ({
      ...prev,
      [id]: { ...prev[id], visible: !prev[id].visible },
    }));
  };

  const setLayerOpacity = (id: BrainLayerId, opacity: number) => {
    setLayers((prev) => ({
      ...prev,
      [id]: { ...prev[id], opacity },
    }));
  };

  const layerItems: Array<{ id: BrainLayerId; label: string; slider?: boolean }> = [
    { id: "cerebrumL", label: "Hémisphère Gauche", slider: true },
    { id: "cerebrumR", label: "Hémisphère Droit", slider: true },
    { id: "cerebellum", label: "Cervelet", slider: true },
    { id: "brainstem", label: "Tronc cérébral", slider: true },
    { id: "vascular", label: "Réseau vasculaire" },
    { id: "slicePlane", label: "Plan de coupe 2D", slider: true },
    { id: "landmarks", label: "Repères anatomiques" },
  ];

  if (!brainGlbAvailable) {
    return (
      <div className={`brain-stage ${compact ? "brain-stage-compact" : ""}`}>
        <div className="fallback-stage">
          <div className="fallback-card">
            <Box size={26} aria-hidden="true" className="fallback-icon" />
            <h3>Maillage 3D introuvable</h3>
            <p>
              Placez le fichier Blender <code>artifacts/human_brain.glb</code> dans le
              dossier <code>artifacts/</code>, puis rechargez la page.
            </p>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div
      className={`brain-stage ${compact ? "brain-stage-compact" : ""}`}
      aria-label="Visualiseur anatomique cérébral 3D"
    >
      {/* Presets caméra flottants */}
      <div className="viewport-presets" role="group" aria-label="Angles de caméra">
        <span className="preset-label-chip">
          <Camera size={12} aria-hidden="true" />
        </span>
        {(
          [
            ["face", "Face"],
            ["right", "Profil D"],
            ["left", "Profil G"],
            ["top", "Dessus"],
            ["back", "Arrière"],
          ] as Array<[BrainCameraPreset, string]>
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            className="viewport-btn"
            onClick={() => applyPreset(id)}
          >
            {label}
          </button>
        ))}
        {hasTumor && (
          <button
            type="button"
            className="viewport-btn viewport-btn-accent"
            onClick={() => applyPreset("tumor")}
          >
            <Crosshair size={12} aria-hidden="true" />
            Focus Tumeur
          </button>
        )}
        <button
          type="button"
          className="viewport-btn"
          onClick={() => applyPreset("reset")}
          aria-label="Réinitialiser la caméra"
        >
          <RotateCcw size={12} aria-hidden="true" />
          Reset
        </button>
      </div>

      {/* Panneau de calques flottant compact */}
      <div className="viewport-layers-wrap">
        <button
          type="button"
          className="viewport-btn viewport-layers-toggle"
          onClick={() => setControlsOpen((prev) => !prev)}
          aria-expanded={controlsOpen}
        >
          {controlsOpen ? <EyeOff size={13} aria-hidden="true" /> : <Eye size={13} aria-hidden="true" />}
          Calques 3D
        </button>

        {controlsOpen && (
          <div className="viewport-layers-panel">
            {layerItems.map((item) => {
              const st = layers[item.id];
              return (
                <div key={item.id} className="layer-row">
                  <button
                    type="button"
                    className={`layer-check ${st.visible ? "layer-check-on" : ""}`}
                    onClick={() => toggleLayer(item.id)}
                    aria-pressed={st.visible}
                  >
                    <span className="layer-dot" aria-hidden="true" />
                    <span>{item.label}</span>
                  </button>
                  {item.slider && st.visible && (
                    <input
                      type="range"
                      min={0.12}
                      max={1}
                      step={0.02}
                      value={st.opacity}
                      aria-label={`Opacité ${item.label}`}
                      onChange={(event) => setLayerOpacity(item.id, Number(event.target.value))}
                    />
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Badge d'honnêteté scientifique 2D -> 3D */}
      <div className="viewport-quality-badge" role="note">
        {planeUnknown
          ? "Plan inconnu — aucune coupe 2D orientée (estimation pédagogique non volumétrique)"
          : projectionQuality === "gradcam_approx"
            ? "Projection approx. Grad-CAM — non volumétrique (coupe 2D unique)"
            : projectionQuality === "uncertain_anchor"
              ? "Localisation incertaine — aucun volume tumoral certain"
              : "Estimation pédagogique depuis coupe 2D unique (non volumétrique)"}
      </div>

      {/* Légende d'orientation radiologique */}
      <div className="viewport-axis-legend" aria-hidden="true">
        <span>+X Gauche</span>
        <span>−X Droit</span>
        <span>+Y Sup.</span>
        <span>+Z Ant.</span>
      </div>

      {/* Fiche de repère statique sélectionnée */}
      {activeStaticLandmark && (
        <div className="viewport-landmark-toast" role="status">
          <div className="landmark-toast-head">
            <MapPin size={13} aria-hidden="true" />
            <strong>{activeStaticLandmark.label}</strong>
            <button
              type="button"
              className="landmark-toast-close"
              onClick={() => setActiveStaticLandmark(null)}
              aria-label="Fermer la note anatomique"
            >
              ×
            </button>
          </div>
          <p>{activeStaticLandmark.role}</p>
        </div>
      )}

      {contextLost ? (
        <div className="fallback-stage">
          <div className="fallback-card">
            <Box size={24} aria-hidden="true" className="fallback-icon" />
            <h3>Contexte WebGL interrompu</h3>
            <p>Le pilote graphique a libéré le contexte 3D. Cliquez pour relancer le rendu.</p>
            <button
              type="button"
              className="btn-secondary-dark"
              onClick={() => {
                setContextLost(false);
                setRetryKey((k) => k + 1);
              }}
            >
              <RotateCcw size={15} aria-hidden="true" />
              Recharger le visualiseur
            </button>
          </div>
        </div>
      ) : (
        <ErrorBoundary
          key={retryKey}
          onReset={() => setRetryKey((k) => k + 1)}
          title="Erreur de chargement 3D"
          description="Impossible de charger /api/brain-model ou d'initialiser WebGL."
        >
          <Canvas
            dpr={[1, 2]}
            performance={{ min: 0.5 }}
            camera={{ position: [2.05, 0.85, 2.35], fov: 36, near: 0.1, far: 40 }}
            gl={{
              antialias: true,
              alpha: false,
              toneMapping: THREE.ACESFilmicToneMapping,
              toneMappingExposure: 1.05,
            }}
            onCreated={({ gl }) => {
              gl.domElement.style.background = "#0b0f19";
              const canvas = gl.domElement;
              const onLost = (event: Event) => {
                event.preventDefault();
                setContextLost(true);
              };
              const onRestored = () => {
                setContextLost(false);
              };
              canvas.addEventListener("webglcontextlost", onLost, false);
              canvas.addEventListener("webglcontextrestored", onRestored, false);
            }}
          >
            <color attach="background" args={["#0b0f19"]} />

            {/* Éclairage procédural hors ligne : aucun HDR distant */}
            <Environment resolution={256} frames={1}>
              <Lightformer
                form="rect"
                intensity={2.1}
                position={[0, 5, 3]}
                scale={[8, 4, 1]}
                color="#eef6ff"
              />
              <Lightformer
                form="circle"
                intensity={1.45}
                position={[-5, 2, 2]}
                scale={4}
                color="#d3f1ef"
              />
              <Lightformer
                form="circle"
                intensity={1.1}
                position={[5, 1, -2]}
                scale={4}
                color="#fbe8d6"
              />
              <Lightformer
                form="ring"
                intensity={0.95}
                position={[0, -4, 0]}
                rotation={[-Math.PI / 2, 0, 0]}
                scale={7}
                color="#9bb1c7"
              />
            </Environment>

            <hemisphereLight args={["#dbeafe", "#1e293b", 0.55]} />
            <directionalLight position={[3.2, 4.5, 3.8]} intensity={1.15} color="#f8fafc" />
            <directionalLight position={[-3.0, -1.5, -3.2]} intensity={0.48} color="#99f6e4" />

            <Suspense fallback={<SceneLoader />}>
              {/* Échelle ×10 : coordonnées locales conservées en mètres exacts */}
              <group scale={[BRAIN_SCALE, BRAIN_SCALE, BRAIN_SCALE]} position={[0, BRAIN_OFFSET_Y, 0]}>
                <GLBBrainMesh layers={layers} />

                <SlicePlaneOverlay
                  plane={plane}
                  position={hasTumor ? tumorPos : [0.0009, -0.0066, 0.0003]}
                  croppedImageB64={croppedImageB64}
                  opacity={layers.slicePlane.opacity}
                  visible={layers.slicePlane.visible}
                />

                {hasTumor && (
                  <TumorMarker
                    position={tumorPos}
                    radius={tumorRadius}
                    label="Lésion"
                    projectionQuality={projectionQuality}
                    planeUnknown={planeUnknown}
                    reducedMotion={reducedMotion}
                  />
                )}

                {/* Repères anatomiques statiques */}
                {layers.landmarks.visible &&
                  STATIC_LANDMARKS.map((lm) => (
                    <Html key={lm.id} position={lm.position} center zIndexRange={[8, 0]}>
                      <button
                        type="button"
                        className="pin-static"
                        onClick={() => {
                          setActiveStaticLandmark(lm);
                          setCameraGoal({
                            position: localMetersToWorld(lm.position).add(
                              new THREE.Vector3(
                                lm.position[0] >= 0 ? 0.65 : -0.65,
                                0.35,
                                lm.position[2] >= 0 ? 0.85 : -0.85
                              )
                            ),
                            target: localMetersToWorld(lm.position),
                          });
                        }}
                      >
                        <span className="pin-static-dot" aria-hidden="true" />
                        {lm.label}
                      </button>
                    </Html>
                  ))}

                {/* Structures voisines proposées par le LLM + lignes directrices */}
                {hasTumor &&
                  annotation?.nearby_structures.map((st, idx) => {
                    const isSelected = selectedStructureIndex === idx;
                    return (
                      <group key={`${st.name}-${idx}`}>
                        <Line
                          points={[tumorPos, st.anchor_3d_meters]}
                          color={isSelected ? "#5eead4" : "#2dd4bf"}
                          lineWidth={isSelected ? 2.2 : 1.1}
                          transparent
                          opacity={isSelected ? 0.95 : 0.55}
                          dashed={!isSelected}
                          dashSize={0.004}
                          gapSize={0.0025}
                        />
                        <Html position={st.anchor_3d_meters} center zIndexRange={[10, 0]}>
                          <button
                            type="button"
                            className={`pin-nearby ${isSelected ? "pin-nearby-active" : ""}`}
                            onClick={() => {
                              onSelectStructure(idx);
                              setActiveStaticLandmark(null);
                              const target = localMetersToWorld(st.anchor_3d_meters);
                              setCameraGoal({
                                position: target.clone().add(
                                  new THREE.Vector3(
                                    st.anchor_3d_meters[0] >= 0 ? 0.65 : -0.65,
                                    0.42,
                                    st.anchor_3d_meters[2] >= 0 ? 0.72 : -0.68
                                  )
                                ),
                                target,
                              });
                            }}
                          >
                            <span className="pin-nearby-dot" aria-hidden="true" />
                            <span>{st.name}</span>
                          </button>
                        </Html>
                      </group>
                    );
                  })}
              </group>
            </Suspense>

            <CameraController
              goal={cameraGoal}
              onGoalComplete={() => setCameraGoal(null)}
            />
          </Canvas>
        </ErrorBoundary>
      )}
    </div>
  );
}
