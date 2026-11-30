export interface Overview {
  synthetic: boolean;
  episodes: number;
  tasks: string[];
  sites: string[];
  demonstrators: number;
  sampled_for_review: number;
  known_defect_counts_from_generator: Record<string, number>;
  episodes_with_any_known_defect: number;
}

export interface SampleEntry {
  episode_id: string;
  task: string;
  capture_site_id: string;
  sampling_kind: string;
  uncertainty_score: number;
  rationale: string;
}

export interface AgreementData {
  agreement: {
    annotators: string[];
    n: number;
    overall_percent_agreement: number;
    mean_pairwise_percent_agreement: number;
    mean_pairwise_kappa: number;
    pairs: Record<string, { percent_agreement: number; cohens_kappa: number }>;
  };
  bootstrap_ci: { observed_agreement: number; ci_low: number; ci_high: number; iterations: number; n: number };
}

export interface Adjudication {
  gold: Array<{ episode_id: string; gold_label: string; gold_defects: string[]; unanimous: boolean; rule: string }>;
  disagreements: number;
  total: number;
  log: Array<{ episode_id: string; labels: Record<string, string>; gold_label: string; rule: string; tie_broken: boolean }>;
  rule: string;
}

export interface DetectorEval {
  per_type: Record<string, { tp: number; fp: number; fn: number; precision: number; recall: number }>;
  overall: { tp: number; fp: number; fn: number; precision: number; recall: number };
  episodes_scored: number;
}

export interface DetectorsData {
  detections: Array<{ episode_id: string; flags: string[]; reasons: Record<string, string> }>;
  detector_eval_on_sampled_set: DetectorEval;
}

export interface Wilson { rate: number; low: number; high: number; n: number }

export interface Uncertainty {
  wilson_by_detector_sampled: Record<string, Wilson>;
  wilson_by_task_full: Record<string, Wilson>;
  agreement_bootstrap_ci: { observed_agreement: number; ci_low: number; ci_high: number };
}

export interface DraftReport {
  status: string;
  published: boolean;
  synthetic: boolean;
  title: string;
  episodes_total: number;
  sampled_for_review: number;
  recommendation: string;
  verdicts: Array<{ scope: string; name: string; episodes: number; flagged: number; flag_rate: number; verdict: string }>;
  detector_eval_on_sampled_set: DetectorEval;
  gate?: { approved: boolean; published: boolean };
}

export interface EvalReport {
  total: number;
  passed: number;
  failed: number;
  slices: Record<string, { total: number; passed: number }>;
  frozen_sha256: string;
}

// Static-demo fallback: GitHub Pages serves no backend, so a GET falls
// back to the frozen snapshot captured from the real API
// (frontend/public/snapshot/*.json). POSTs never run against the
// snapshot: approve/publish need the live backend.
let demoMode = false;
export function isDemoMode(): boolean {
  return demoMode;
}

const SNAPSHOT: Record<string, string> = {
  "/api/overview": "overview",
  "/api/sample": "sample",
  "/api/agreement": "agreement",
  "/api/adjudication": "adjudication",
  "/api/detectors": "detectors",
  "/api/uncertainty": "uncertainty",
  "/api/report": "report",
  "/api/eval": "eval",
  "/api/audit": "audit",
};

async function get<T>(path: string): Promise<T> {
  let response: Response | null = null;
  try {
    response = await fetch(path);
  } catch {
    response = null;
  }
  if (response !== null && response.ok) {
    return response.json() as Promise<T>;
  }
  const name = SNAPSHOT[path];
  if (name) {
    const snapshot = await fetch(`${import.meta.env.BASE_URL}snapshot/${name}.json`);
    if (snapshot.ok) {
      demoMode = true;
      return snapshot.json() as Promise<T>;
    }
  }
  throw new Error(`${path} failed: no live API and no snapshot available`);
}

async function post<T>(path: string): Promise<T> {
  let response: Response;
  try {
    response = await fetch(path, { method: "POST" });
  } catch {
    throw new Error("Static demo: this action needs the live API — run the FastAPI backend locally. Nothing was published.");
  }
  if (!response.ok) {
    const text = await response.text();
    throw new Error(`${path} failed: ${response.status} ${text}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  overview: () => get<Overview>("/api/overview"),
  sample: () => get<SampleEntry[]>("/api/sample"),
  agreement: () => get<AgreementData>("/api/agreement"),
  adjudication: () => get<Adjudication>("/api/adjudication"),
  detectors: () => get<DetectorsData>("/api/detectors"),
  uncertainty: () => get<Uncertainty>("/api/uncertainty"),
  report: () => get<DraftReport>("/api/report"),
  evalReport: () => get<EvalReport>("/api/eval"),
  audit: () => get<Array<{ seq: number; tool: string; detail: string }>>("/api/audit"),
  approve: () => post<{ approved: boolean; published: boolean }>("/api/report/approve"),
  publish: () => post<DraftReport>("/api/report/publish"),
};
