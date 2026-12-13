import { useEffect, useState, type ReactNode } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Clock3,
  Database,
  Gauge,
  Layers3,
} from "lucide-react";

import {
  fetchHistory,
  getApiErrorMessage,
  type AnalysisResult,
  type HistoryRecord,
} from "../services/api";

function formatDate(value: string): string {
  const date = new Date(value);

  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString();
}

function formatNumber(value: number | null): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(4)
    : "Not provided";
}

function formatRate(value: number | null): string {
  return typeof value === "number" && Number.isFinite(value)
    ? `${value.toFixed(2)}%`
    : "Not provided";
}

function formatFault(value: string | null): string {
  return value
    ? value.replace(/[_-]+/g, " ")
    : "Not provided";
}

function toAnalysis(record: HistoryRecord): AnalysisResult {
  return {
    analysis_id: record.id,
    machine_id: record.machine_id,
    filename: record.filename,
    status: record.status,
    predicted_fault: record.predicted_fault,
    fault_distribution: record.fault_distribution,
    average_confidence: record.average_confidence,
    anomaly_rate: record.anomaly_rate,
    mean_anomaly_score: record.mean_anomaly_score,
    windows_analyzed: record.windows_analyzed,
    maintenance_recommendation: record.maintenance_recommendation,
    created_at: record.created_at,
  };
}

type DashboardMetricProps = {
  icon: ReactNode;
  label: string;
  value: string | number;
  helper: string;
};

function DashboardMetric({
  icon,
  label,
  value,
  helper,
}: DashboardMetricProps) {
  return (
    <article className="analysis-metric dashboard-metric">
      <div className="analysis-metric__heading">
        <span className="analysis-metric__label">{label}</span>
        <span className="analysis-metric__icon" aria-hidden="true">
          {icon}
        </span>
      </div>

      <strong className="analysis-metric__value">{value}</strong>
      <span className="analysis-metric__caption">{helper}</span>
    </article>
  );
}

export default function Dashboard() {
  const navigate = useNavigate();

  const [records, setRecords] = useState<HistoryRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let isMounted = true;

    async function loadHistory() {
      setIsLoading(true);
      setError("");

      try {
        const response = await fetchHistory({ limit: 50 });

        if (isMounted) {
          setRecords(response.history);
          setTotal(response.total);
        }
      } catch (requestError) {
        if (isMounted) {
          setError(getApiErrorMessage(requestError));
        }
      } finally {
        if (isMounted) {
          setIsLoading(false);
        }
      }
    }

    void loadHistory();

    return () => {
      isMounted = false;
    };
  }, [refreshKey]);

  const machineCount = new Set(
    records.map((record) => record.machine_id)
  ).size;

  const latest = records[0];

  function openAnalysis(record: HistoryRecord) {
    const analysis = toAnalysis(record);

    sessionStorage.setItem(
      "machinaguard:last-analysis",
      JSON.stringify(analysis)
    );

    navigate("/analysis", {
      state: { analysis },
    });
  }

  return (
    <div className="dashboard-page">
      <section className="dashboard-hero">
        <div className="dashboard-hero__content">
          <span className="dashboard-hero__eyebrow">
            <Activity size={14} aria-hidden="true" />
            PREDICTIVE MAINTENANCE WORKSPACE
          </span>

          <h2>Understand machine signals with AI</h2>

          <p>
            Upload vibration data, review model outputs, and explore
            inspection suggestions—all in one workspace.
          </p>

          <Link className="dashboard-hero__button" to="/upload">
            Analyze a signal
            <ArrowRight size={16} aria-hidden="true" />
          </Link>
        </div>

        <div className="dashboard-workflow" aria-label="Analysis workflow">
          <div className="dashboard-workflow__step">
            <span className="dashboard-workflow__icon">
              <Database size={17} aria-hidden="true" />
            </span>
            <span>
              <strong>Signal data</strong>
              <small>Upload a vibration CSV</small>
            </span>
          </div>

          <ArrowRight
            className="dashboard-workflow__arrow"
            size={16}
            aria-hidden="true"
          />

          <div className="dashboard-workflow__step">
            <span className="dashboard-workflow__icon">
              <Gauge size={17} aria-hidden="true" />
            </span>
            <span>
              <strong>Model analysis</strong>
              <small>Review returned metrics</small>
            </span>
          </div>

          <ArrowRight
            className="dashboard-workflow__arrow"
            size={16}
            aria-hidden="true"
          />

          <div className="dashboard-workflow__step">
            <span className="dashboard-workflow__icon">
              <Layers3 size={17} aria-hidden="true" />
            </span>
            <span>
              <strong>Inspection</strong>
              <small>Consider suggestions</small>
            </span>
          </div>
        </div>
      </section>

      {isLoading && (
        <section className="dashboard-message" role="status">
          Loading analysis history…
        </section>
      )}

      {!isLoading && error && (
        <section className="dashboard-message dashboard-message--error" role="alert">
          <div>
            <strong>Could not load dashboard data</strong>
            <p>{error}</p>
          </div>

          <button
            className="secondary-link"
            type="button"
            onClick={() => setRefreshKey((current) => current + 1)}
          >
            Try again
          </button>
        </section>
      )}

      {!isLoading && !error && (
        <>
          <section
            className="dashboard-section"
            aria-label="Analysis overview"
          >
            <div className="dashboard-section__heading">
              <div>
                <p className="eyebrow">AT A GLANCE</p>
                <h3>Analysis overview</h3>
              </div>

              <span className="dashboard-record-count">
                <span className="dashboard-record-count__dot" />
                Data from backend history
              </span>
            </div>

            <div className="analysis-metrics dashboard-metrics">
              <DashboardMetric
                icon={<Database size={17} />}
                label="Analysis records"
                value={total}
                helper="Total records reported by the backend."
              />

              <DashboardMetric
                icon={<Layers3 size={17} />}
                label="Machines in recent results"
                value={machineCount}
                helper="Unique machine IDs in the latest 50 records."
              />

              <DashboardMetric
                icon={<Activity size={17} />}
                label="Latest anomaly rate"
                value={latest ? formatRate(latest.anomaly_rate) : "—"}
                helper="Percentage returned by the backend."
              />

              <DashboardMetric
                icon={<Gauge size={17} />}
                label="Latest mean anomaly score"
                value={
                  latest
                    ? formatNumber(latest.mean_anomaly_score)
                    : "—"
                }
                helper="Anomaly score, not failure probability."
              />
            </div>
          </section>

          {records.length === 0 ? (
            <section className="dashboard-empty">
              <span className="dashboard-empty__icon" aria-hidden="true">
                <Activity size={22} />
              </span>

              <div>
                <p className="eyebrow">YOUR WORKSPACE</p>
                <h3>No analyses yet</h3>
                <p>
                  Upload a supported vibration CSV to create your first
                  analysis record.
                </p>
              </div>

              <Link className="secondary-link" to="/upload">
                Get started
                <ArrowUpRight size={15} aria-hidden="true" />
              </Link>
            </section>
          ) : (
            <section className="dashboard-section dashboard-recent">
              <div className="dashboard-section__heading">
                <div>
                  <p className="eyebrow">LATEST ACTIVITY</p>
                  <h3>Recent analyses</h3>
                </div>

                <Link className="secondary-link" to="/history">
                  View all history
                  <ArrowUpRight size={15} aria-hidden="true" />
                </Link>
              </div>

              <div className="dashboard-table-scroll">
                <table className="history-table dashboard-table">
                  <thead>
                    <tr>
                      <th>Machine</th>
                      <th>Analysis date</th>
                      <th>Analysis status</th>
                      <th>Predicted fault</th>
                      <th>Anomaly rate</th>
                      <th>Mean anomaly score</th>
                      <th>Result</th>
                    </tr>
                  </thead>

                  <tbody>
                    {records.slice(0, 6).map((record) => (
                      <tr key={record.id}>
                        <td>
                          <span className="dashboard-machine">
                            <span className="dashboard-machine__icon">
                              <Activity size={14} aria-hidden="true" />
                            </span>
                            <strong>{record.machine_id}</strong>
                          </span>
                        </td>

                        <td>
                          <span className="dashboard-date">
                            <Clock3 size={13} aria-hidden="true" />
                            {formatDate(record.created_at)}
                          </span>
                        </td>

                        <td>
                          <span className="dashboard-status">
                            {record.status}
                          </span>
                        </td>

                        <td>{formatFault(record.predicted_fault)}</td>
                        <td>{formatRate(record.anomaly_rate)}</td>
                        <td>
                          {formatNumber(record.mean_anomaly_score)}
                        </td>

                        <td>
                          <button
                            className="history-view-button"
                            type="button"
                            onClick={() => openAnalysis(record)}
                          >
                            View result
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              <p className="dashboard-table-note">
                Analysis status describes the processing result; it is not a
                machine-health classification. Scores and rates are shown as
                returned by the backend.
              </p>
            </section>
          )}
        </>
      )}
    </div>
  );
}