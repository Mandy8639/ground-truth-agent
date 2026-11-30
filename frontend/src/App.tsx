import { useCallback, useEffect, useState } from "react";
import {
  api,
  isDemoMode,
  type Adjudication,
  type AgreementData,
  type DetectorsData,
  type DraftReport,
  type EvalReport,
  type Overview,
  type SampleEntry,
  type Uncertainty,
} from "./api";

type View = "overview" | "sample" | "agreement" | "detectors" | "report";

export default function App() {
  const [view, setView] = useState<View>("overview");
  const [overview, setOverview] = useState<Overview | null>(null);
  const [sample, setSample] = useState<SampleEntry[]>([]);
  const [agreement, setAgreement] = useState<AgreementData | null>(null);
  const [adjudication, setAdjudication] = useState<Adjudication | null>(null);
  const [detectors, setDetectors] = useState<DetectorsData | null>(null);
  const [uncertainty, setUncertainty] = useState<Uncertainty | null>(null);
  const [report, setReport] = useState<DraftReport | null>(null);
  const [evalReport, setEvalReport] = useState<EvalReport | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);
  const [demoMode, setDemoMode] = useState(false);

  const load = useCallback(async () => {
    try {
      const [o, s, a, adj, d, u, r, ev] = await Promise.all([
        api.overview(), api.sample(), api.agreement(), api.adjudication(),
        api.detectors(), api.uncertainty(), api.report(), api.evalReport(),
      ]);
      setOverview(o); setSample(s); setAgreement(a); setAdjudication(adj);
      setDetectors(d); setUncertainty(u); setReport(r); setEvalReport(ev);
      setDemoMode(isDemoMode());
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load data");
    }
  }, []);

  useEffect(() => { void load(); }, [load]);

  async function approve() {
    try {
      await api.approve();
      setNotice("Draft approved at the human gate. It can now be published exactly once.");
      await load();
    } catch (err) { setError(err instanceof Error ? err.message : "Approve failed"); }
  }

  async function publish() {
    try {
      await api.publish();
      setNotice("Report published (exactly once). A second publish is refused by the gate.");
      await load();
    } catch (err) { setError(err instanceof Error ? err.message : "Publish failed"); }
  }

  const flagged = detectors ? detectors.detections.filter((d) => d.flags.length > 0) : [];

  return (
    <div className="app">
      <div className="banner">SYNTHETIC DATA — every episode, annotator, and rating on this page is generated. No real demonstration data is used.</div>
      <header>
        <div>
          <h1>Ground Truth Agent</h1>
          <p className="subtitle">
            Evals &amp; data quality for human demonstration data: a ground-truth pipeline
            (stratified + uncertainty sampling → simulated annotation → agreement →
            adjudication to gold labels), five data-quality detectors scored against the
            generator&apos;s known defect truth, uncertainty intervals, and a draft quality
            report behind a human gate. Built for the Mecka AI MTS, Evals &amp; Data Quality role.
            Not affiliated with Mecka.
          </p>
        </div>
        <div className="header-stats">
          <span>Episodes: {overview ? overview.episodes : "—"} (synthetic)</span>
          <span>Review sample: {overview ? overview.sampled_for_review : "—"}</span>
          <span>Eval: {evalReport ? `${evalReport.passed}/${evalReport.total}` : "—"}</span>
          <span>
            Agreement: {agreement ? `${Math.round(agreement.agreement.overall_percent_agreement * 10000) / 100}%` : "—"}
            {" "}· mean kappa {agreement ? agreement.agreement.mean_pairwise_kappa : "—"}
          </span>
          <span>
            Detector P/R: {detectors ? `${detectors.detector_eval_on_sampled_set.overall.precision} / ${detectors.detector_eval_on_sampled_set.overall.recall}` : "—"}
          </span>
        </div>
      </header>

      {demoMode && (
        <div className="alert ok"><span>Static demo — runs entirely in the browser from a frozen snapshot of the real API data. Approve/publish need the live API: run the FastAPI backend locally (see README).</span></div>
      )}
      {error && (<div className="alert error"><span>{error}</span><button onClick={() => setError(null)}>Dismiss</button></div>)}
      {notice && (<div className="alert ok"><span>{notice}</span><button onClick={() => setNotice(null)}>Dismiss</button></div>)}

      <div className="tabs">
        {(["overview", "sample", "agreement", "detectors", "report"] as View[]).map((v) => (
          <button key={v} className={view === v ? "tab active" : "tab"} onClick={() => setView(v)}>
            {v === "overview" ? "Dataset overview" : v === "sample" ? "Review queue" : v === "agreement" ? "Agreement & adjudication" : v === "detectors" ? "Detector findings" : "Uncertainty & report"}
          </button>
        ))}
        <button className="tab refresh" onClick={() => void load()}>Refresh</button>
      </div>

      {view === "overview" && overview && (
        <section>
          <h2>Dataset overview (synthetic)</h2>
          <div className="cards">
            <div className="card"><h3>Episodes</h3><p>{overview.episodes} episodes · {overview.demonstrators} demonstrators</p><p className="muted">Tasks: {overview.tasks.join(", ")}</p><p className="muted">Sites: {overview.sites.join(", ")}</p></div>
            <div className="card"><h3>Known defects (generator truth)</h3><p>{overview.episodes_with_any_known_defect} episodes carry at least one injected defect</p><p className="muted">{Object.entries(overview.known_defect_counts_from_generator).map(([k, v]) => `${k}: ${v}`).join(" · ")}</p></div>
            <div className="card"><h3>Ground-truth pipeline</h3><p>{overview.sampled_for_review} episodes sampled for human review</p><p className="muted">Stratified across tasks/sites + uncertainty-directed (low tracking / auto-label confidence first). Gold labels by majority vote, ties broken by the highest-reliability annotator.</p></div>
          </div>
          {report && (
            <>
              <h3>Quality verdicts by task / site (detector flag rate)</h3>
              <table><thead><tr><th>Scope</th><th>Name</th><th>Episodes</th><th>Flagged</th><th>Flag rate</th><th>Verdict</th></tr></thead>
              <tbody>{report.verdicts.map((v) => (<tr key={`${v.scope}-${v.name}`} className={v.verdict === "review" ? "drift" : undefined}><td>{v.scope}</td><td>{v.name}</td><td>{v.episodes}</td><td>{v.flagged}</td><td>{v.flag_rate}</td><td>{v.verdict}</td></tr>))}</tbody></table>
            </>
          )}
        </section>
      )}

      {view === "sample" && (
        <section>
          <h2>Human review queue ({sample.length} episodes)</h2>
          <p className="muted">Each episode carries its sampling rationale: uncertainty-directed picks surface where label noise concentrates; stratified picks guarantee every task/site stratum is represented in the gold set.</p>
          <table><thead><tr><th>Episode</th><th>Task</th><th>Site</th><th>Kind</th><th>Uncertainty</th><th>Rationale</th></tr></thead>
          <tbody>{sample.map((s) => (<tr key={s.episode_id}><td>{s.episode_id}</td><td>{s.task}</td><td>{s.capture_site_id}</td><td>{s.sampling_kind}</td><td>{s.uncertainty_score}</td><td>{s.rationale}</td></tr>))}</tbody></table>
        </section>
      )}

      {view === "agreement" && agreement && adjudication && (
        <section>
          <h2>Inter-annotator agreement (3 simulated annotators)</h2>
          <div className="cards">
            <div className="card"><h3>Overall agreement</h3><p>{agreement.agreement.overall_percent_agreement} (all three agree)</p><p className="muted">Bootstrap 95% CI [{agreement.bootstrap_ci.ci_low}, {agreement.bootstrap_ci.ci_high}] over {agreement.bootstrap_ci.iterations} resamples, n={agreement.bootstrap_ci.n}</p></div>
            <div className="card"><h3>Mean pairwise kappa</h3><p>{agreement.agreement.mean_pairwise_kappa}</p><p className="muted">Mean pairwise percent agreement {agreement.agreement.mean_pairwise_percent_agreement}</p></div>
            <div className="card"><h3>Adjudication</h3><p>{adjudication.total} gold labels · {adjudication.disagreements} disagreements</p><p className="muted">{adjudication.rule}</p></div>
          </div>
          <h3>Pairwise agreement</h3>
          <table><thead><tr><th>Pair</th><th>Percent agreement</th><th>Cohen&apos;s kappa</th></tr></thead>
          <tbody>{Object.entries(agreement.agreement.pairs).map(([pair, v]) => (<tr key={pair}><td>{pair.replace("__", " vs ")}</td><td>{v.percent_agreement}</td><td>{v.cohens_kappa}</td></tr>))}</tbody></table>
          <h3>Disagreement log (every disagreement, with its resolution rule)</h3>
          <table><thead><tr><th>Episode</th><th>Labels</th><th>Gold</th><th>Rule</th></tr></thead>
          <tbody>{adjudication.log.map((row) => (<tr key={row.episode_id}><td>{row.episode_id}</td><td>{Object.entries(row.labels).map(([a, l]) => `${a}: ${l}`).join(" · ")}</td><td>{row.gold_label}</td><td>{row.rule}{row.tie_broken ? " (tie broken)" : ""}</td></tr>))}</tbody></table>
        </section>
      )}

      {view === "detectors" && detectors && (
        <section>
          <h2>Detector findings</h2>
          <div className="cards">
            <div className="card"><h3>Overall (sampled set, vs known truth)</h3><p>Precision {detectors.detector_eval_on_sampled_set.overall.precision} · recall {detectors.detector_eval_on_sampled_set.overall.recall}</p><p className="muted">TP {detectors.detector_eval_on_sampled_set.overall.tp} / FP {detectors.detector_eval_on_sampled_set.overall.fp} / FN {detectors.detector_eval_on_sampled_set.overall.fn} over {detectors.detector_eval_on_sampled_set.episodes_scored} sampled episodes</p></div>
            {Object.entries(detectors.detector_eval_on_sampled_set.per_type).map(([name, v]) => (
              <div className="card" key={name}><h3>{name}</h3><p>P {v.precision} · R {v.recall}</p><p className="muted">TP {v.tp} / FP {v.fp} / FN {v.fn}</p></div>
            ))}
          </div>
          <h3>Flagged episodes ({flagged.length} of {detectors.detections.length})</h3>
          <table><thead><tr><th>Episode</th><th>Flags</th><th>Reasons</th></tr></thead>
          <tbody>{flagged.map((d) => (<tr key={d.episode_id}><td>{d.episode_id}</td><td>{d.flags.join(", ")}</td><td>{Object.values(d.reasons).join("; ")}</td></tr>))}</tbody></table>
        </section>
      )}

      {view === "report" && uncertainty && report && (
        <section>
          <h2>Uncertainty &amp; the gated draft report</h2>
          <div className="cards">
            <div className="card"><h3>Draft report</h3><p>Status: {report.status} · published: {report.published ? "yes" : "no"}</p><p className="muted">{report.recommendation}</p>
              <div className="actions">
                <button onClick={() => void approve()} disabled={demoMode}>Approve draft (gate)</button>
                <button onClick={() => void publish()} disabled={demoMode}>Publish (exactly once)</button>
              </div>
              {demoMode && <p className="muted">Gate actions are disabled in the static demo — start the API locally.</p>}
            </div>
            <div className="card"><h3>Agreement CI</h3><p>Observed {uncertainty.agreement_bootstrap_ci.observed_agreement}</p><p className="muted">Bootstrap 95% CI [{uncertainty.agreement_bootstrap_ci.ci_low}, {uncertainty.agreement_bootstrap_ci.ci_high}]</p></div>
            {evalReport && (<div className="card"><h3>Frozen eval</h3><p>{evalReport.passed}/{evalReport.total} passed</p><p className="muted">{Object.entries(evalReport.slices).map(([k, v]) => `${k}: ${v.passed}/${v.total}`).join(" · ")}</p></div>)}
          </div>
          <h3>Wilson score intervals — defect rate per detector (sampled set)</h3>
          <table><thead><tr><th>Detector</th><th>Rate</th><th>95% CI</th><th>n</th></tr></thead>
          <tbody>{Object.entries(uncertainty.wilson_by_detector_sampled).map(([k, v]) => (<tr key={k}><td>{k}</td><td>{v.rate}</td><td>[{v.low}, {v.high}]</td><td>{v.n}</td></tr>))}</tbody></table>
          <h3>Wilson score intervals — flagged share per task (full dataset)</h3>
          <table><thead><tr><th>Task</th><th>Rate</th><th>95% CI</th><th>n</th></tr></thead>
          <tbody>{Object.entries(uncertainty.wilson_by_task_full).map(([k, v]) => (<tr key={k}><td>{k}</td><td>{v.rate}</td><td>[{v.low}, {v.high}]</td><td>{v.n}</td></tr>))}</tbody></table>
        </section>
      )}
    </div>
  );
}
