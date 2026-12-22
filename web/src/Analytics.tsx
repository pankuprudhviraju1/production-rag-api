import { useState, useEffect } from "react";
import { RefreshCw, Activity, Timer, Database, Coins } from "lucide-react";
import { api, modes, type MetricsData, type Mode } from "./api";

export function Analytics({ onError }: { onError: (e: unknown) => void }) {
  const [stats, setStats] = useState<MetricsData>();
  const [busy, setBusy] = useState(false);
  function load() {
    setBusy(true);
    api<MetricsData>("metrics")
      .then(setStats)
      .catch(onError)
      .finally(() => setBusy(false));
  }
  useEffect(load, []);
  const report = stats?.evaluation;
  const percent = (n: number | null) =>
    n === null ? "—" : (n * 100).toFixed(1) + "%";
  return (
    <section className="subpage">
      <div className="pageHeading">
        <h1>Analytics</h1>
        <button className="secondary" onClick={load} disabled={busy}>
          <RefreshCw size={16} className={busy ? "spin" : ""} /> Refresh
        </button>
      </div>
      <p>Activity from the last 500 answers in this workspace.</p>
      {stats && (
        <>
          <div className="metrics">
            <article>
              <span>
                <Activity />
                Questions
              </span>
              <strong>{stats.questions}</strong>
            </article>
            <article>
              <span>
                <Timer />
                p95 latency
              </span>
              <strong>
                {stats.p95_ms === null ? "—" : stats.p95_ms.toFixed(0) + " ms"}
              </strong>
            </article>
            <article>
              <span>
                <Database />
                Cache hits
              </span>
              <strong>{percent(stats.cache_rate)}</strong>
            </article>
            <article>
              <span>
                <Coins />
                API cost / query
              </span>
              <strong>
                {stats.cost_per_query === null
                  ? "—"
                  : "$" + stats.cost_per_query.toFixed(5)}
              </strong>
            </article>
          </div>
          <div className="counts">
            <span>{stats.abstentions} unanswered</span>
            <span>{stats.fallbacks} fallbacks</span>
            <span>{stats.positive} helpful</span>
            <span>{stats.negative} unhelpful</span>
            <span>{stats.errors} errors since start</span>
          </div>
          {report && (
            <div className="benchmark">
              <h2>Retrieval benchmark</h2>
              <p>
                Saved evaluation on {report.queries} synthetic questions and{" "}
                {report.passages} passages. Timings exclude answer generation.
              </p>
              <div className="tablewrap">
                <table>
                  <thead>
                    <tr>
                      <th>Method</th>
                      <th>Recall@5</th>
                      <th>MRR@5</th>
                      <th>p95 latency</th>
                    </tr>
                  </thead>
                  <tbody>
                    {(["vector", "hybrid", "rerank"] as Mode[]).map((key) => {
                      const m = report.modes[key];
                      return (
                        <tr key={key}>
                          <td>{modes[key]}</td>
                          <td>
                            <div className="recall">
                              <div>
                                <i style={{ width: percent(m.recall_at_5) }} />
                              </div>
                              {percent(m.recall_at_5)}
                            </div>
                          </td>
                          <td>{m.mrr_at_5.toFixed(3)}</td>
                          <td>{m.p95_ms.toFixed(1)} ms</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="pass">
                {report.qa.passed} of {report.qa.total} PDF answer, citation and
                abstention checks passed.
              </div>
            </div>
          )}
        </>
      )}
    </section>
  );
}
