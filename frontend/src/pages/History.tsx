import { useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
  Clock3,
  Database,
  FileText,
  RefreshCw,
  Search,
} from "lucide-react";

import {
  fetchHistory,
  getApiErrorMessage,
  type AnalysisResult,
  type HistoryRecord,
} from "../services/api";

function formatDate(value: string): string {
  const normalized = value.includes("T")
    ? value
    : value.replace(" ", "T");

  const date = new Date(normalized);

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

export default function History() {
  const navigate = useNavigate();

  const [records, setRecords] = useState<HistoryRecord[]>([]);
  const [total, setTotal] = useState(0);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [search, setSearch] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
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

  const statuses = useMemo(
    () => [...new Set(records.map((record) => record.status))].sort(),
    [records]
  );

  const filteredRecords = useMemo(() => {
    const query = search.trim().toLowerCase();

    return records.filter((record) => {
      const matchesSearch =
        query.length === 0 ||
        record.machine_id.toLowerCase().includes(query) ||
        record.filename.toLowerCase().includes(query) ||
        (record.predicted_fault ?? "").toLowerCase().includes(query);

      const matchesStatus =
        statusFilter.length === 0 ||
        record.status === statusFilter;

      return matchesSearch && matchesStatus;
    });
  }, [records, search, statusFilter]);

  const machineCount = new Set(
    records.map((record) => record.machine_id)
  ).size;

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
    <div className="history-page">
      <header className="history-heading">
        <div>
          <p className="eyebrow">RESULTS LIBRARY</p>
          <h2>Analysis history</h2>
          <p>
            Review saved model outputs and reopen an analysis. Records are
            returned newest first by the backend.
          </p>
        </div>

        <Link className="analysis-new-button" to="/upload">
          New analysis
          <ArrowUpRight size={15} aria-hidden="true" />
        </Link>
      </header>

      <section className="history-summary" aria-label="History summary">
        <article className="history-summary-card">
          <span className="history-summary-card__icon">
            <Database size={17} aria-hidden="true" />
          </span>
          <span className="history-summary-card__text">
            <small>Total records</small>
            <strong>{isLoading ? "—" : total}</strong>
          </span>
        </article>

        <article className="history-summary-card">
          <span className="history-summary-card__icon">
            <Activity size={17} aria-hidden="true" />
          </span>
          <span className="history-summary-card__text">
            <small>Machines in latest 50</small>
            <strong>{isLoading ? "—" : machineCount}</strong>
          </span>
        </article>

        <article className="history-summary-card">
          <span className="history-summary-card__icon">
            <FileText size={17} aria-hidden="true" />
          </span>
          <span className="history-summary-card__text">
            <small>Loaded records</small>
            <strong>{isLoading ? "—" : records.length}</strong>
          </span>
        </article>
      </section>

      <section className="history-browser">
        <div className="history-browser__heading">
          <div>
            <p className="eyebrow">SAVED ANALYSES</p>
            <h3>Browse results</h3>
          </div>

          <button
            className="history-refresh-button"
            type="button"
            disabled={isLoading}
            onClick={() => setRefreshKey((current) => current + 1)}
          >
            <RefreshCw
              size={14}
              className={isLoading ? "history-refresh-icon is-spinning" : ""}
              aria-hidden="true"
            />
            {isLoading ? "Loading…" : "Refresh"}
          </button>
        </div>

        <div className="history-toolbar">
          <label className="history-search">
            <Search size={16} aria-hidden="true" />
            <span className="visually-hidden">Search analyses</span>
            <input
              type="search"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Search machine, filename, or fault"
              disabled={isLoading || !!error}
            />
          </label>

          <label className="history-filter">
            <span>Status</span>
            <select
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
              disabled={isLoading || !!error}
            >
              <option value="">All statuses</option>
              {statuses.map((status) => (
                <option key={status} value={status}>
                  {status}
                </option>
              ))}
            </select>
          </label>

          <span className="history-match-count">
            {isLoading
              ? "Loading records…"
              : `${filteredRecords.length} shown`}
          </span>
        </div>

        {isLoading && (
          <div className="history-state" role="status">
            <span className="loading-dot" aria-hidden="true" />
            Loading analysis history…
          </div>
        )}

        {!isLoading && error && (
          <div className="history-state history-state--error" role="alert">
            <div>
              <strong>Could not load analysis history</strong>
              <p>{error}</p>
            </div>

            <button
              className="secondary-link"
              type="button"
              onClick={() => setRefreshKey((current) => current + 1)}
            >
              Try again
            </button>
          </div>
        )}

        {!isLoading && !error && records.length === 0 && (
          <div className="history-state history-state--empty">
            <span className="history-empty-icon" aria-hidden="true">
              <Database size={22} />
            </span>

            <div>
              <strong>No analysis records yet</strong>
              <p>
                Once you run an analysis, its saved results will appear here.
              </p>
            </div>

            <Link className="secondary-link" to="/upload">
              Upload a signal
              <ArrowUpRight size={14} aria-hidden="true" />
            </Link>
          </div>
        )}

        {!isLoading &&
          !error &&
          records.length > 0 &&
          filteredRecords.length === 0 && (
            <div className="history-state history-state--empty">
              <span className="history-empty-icon" aria-hidden="true">
                <Search size={20} />
              </span>

              <div>
                <strong>No matching analyses</strong>
                <p>Try another search term or clear the status filter.</p>
              </div>

              <button
                className="secondary-link"
                type="button"
                onClick={() => {
                  setSearch("");
                  setStatusFilter("");
                }}
              >
                Clear filters
              </button>
            </div>
          )}

        {!isLoading && !error && filteredRecords.length > 0 && (
          <div className="history-table-scroll">
            <table className="history-table history-table--polished">
              <thead>
                <tr>
                  <th>Machine / file</th>
                  <th>
                    <span className="history-th-icon">
                      <Clock3 size={12} aria-hidden="true" />
                      Date
                    </span>
                  </th>
                  <th>Analysis status</th>
                  <th>Predicted fault</th>
                  <th>Anomaly rate</th>
                  <th>Mean score</th>
                  <th>Confidence</th>
                  <th>Windows</th>
                  <th />
                </tr>
              </thead>

              <tbody>
                {filteredRecords.map((record) => (
                  <tr key={record.id}>
                    <td>
                      <span className="history-machine-cell">
                        <span className="history-machine-cell__icon">
                          <Activity size={15} aria-hidden="true" />
                        </span>
                        <span>
                          <strong>{record.machine_id}</strong>
                          <small>{record.filename}</small>
                        </span>
                      </span>
                    </td>

                    <td className="history-date-cell">
                      {formatDate(record.created_at)}
                    </td>

                    <td>
                      <span className="history-process-status">
                        {record.status}
                      </span>
                    </td>

                    <td>
                      <span className="history-fault">
                        {formatFault(record.predicted_fault)}
                      </span>
                    </td>

                    <td>{formatRate(record.anomaly_rate)}</td>
                    <td>{formatNumber(record.mean_anomaly_score)}</td>
                    <td>{formatNumber(record.average_confidence)}</td>
                    <td>{record.windows_analyzed}</td>

                    <td>
                      <button
                        className="history-open-button"
                        type="button"
                        onClick={() => openAnalysis(record)}
                        aria-label={`Open analysis for ${record.machine_id}`}
                      >
                        Open
                        <ArrowUpRight size={13} aria-hidden="true" />
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <p className="history-footnote">
          The mean anomaly score is not a failure probability. “Analysis
          status” describes processing, not machine health. Confidence is
          shown as returned and is not diagnostic certainty.
        </p>
      </section>
    </div>
  );
}