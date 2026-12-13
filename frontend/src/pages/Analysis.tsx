import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import {
  Activity,
  ArrowUpRight,
  BadgeCheck,
  Clock3,
  FileText,
  Gauge,
  Info,
  Layers3,
  Wrench,
  type LucideIcon,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import type { AnalysisResult } from "../services/api";

type RouteState = {
  analysis?: unknown;
} | null;

type MetricTileProps = {
  icon: LucideIcon;
  label: string;
  value: string;
  caption: string;
};

function MetricTile({
  icon: Icon,
  label,
  value,
  caption,
}: MetricTileProps) {
  return (
    <article className="analysis-metric">
      <div className="analysis-metric__heading">
        <span className="analysis-metric__label">{label}</span>
        <span className="analysis-metric__icon" aria-hidden="true">
          <Icon size={17} />
        </span>
      </div>

      <strong className="analysis-metric__value">{value}</strong>
      <span className="analysis-metric__caption">{caption}</span>
    </article>
  );
}

function isAnalysisResult(value: unknown): value is AnalysisResult {
  if (!value || typeof value !== "object") {
    return false;
  }

  const result = value as Partial<AnalysisResult>;

  return (
    typeof result.analysis_id === "number" &&
    typeof result.machine_id === "string" &&
    typeof result.status === "string"
  );
}

function readStoredAnalysis(): AnalysisResult | null {
  try {
    const stored = sessionStorage.getItem("machinaguard:last-analysis");

    if (!stored) {
      return null;
    }

    const parsed: unknown = JSON.parse(stored);
    return isAnalysisResult(parsed) ? parsed : null;
  } catch {
    return null;
  }
}

function formatNumber(value: number | null | undefined): string {
  return typeof value === "number" && Number.isFinite(value)
    ? value.toFixed(4)
    : "Not provided";
}

function formatFault(value: string | null | undefined): string {
  if (!value) {
    return "Not provided";
  }

  return value
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function formatAction(action: unknown): string {
  if (typeof action === "string") {
    return action;
  }

  if (typeof action === "number" || typeof action === "boolean") {
    return String(action);
  }

  if (action && typeof action === "object") {
    const item = action as Record<string, unknown>;

    for (const key of ["action", "description", "recommendation"]) {
      if (typeof item[key] === "string") {
        return item[key] as string;
      }
    }

    return JSON.stringify(action);
  }

  return "Recommendation details unavailable.";
}

function formatTimestamp(value: string | undefined): string {
  if (!value) {
    return "Not provided";
  }

  const date = new Date(value);
  return Number.isNaN(date.getTime())
    ? value
    : date.toLocaleString();
}

export default function Analysis() {
  const location = useLocation();
  const routeState = location.state as RouteState;

  const [analysis] = useState<AnalysisResult | null>(() => {
    if (isAnalysisResult(routeState?.analysis)) {
      return routeState.analysis;
    }

    return readStoredAnalysis();
  });

  if (!analysis) {
    return (
      <section className="welcome-card">
        <p className="eyebrow">ANALYSIS RESULTS</p>
        <h2>No analysis result yet</h2>
        <p>
          Upload a supported CSV file and run an analysis to see the
          backend’s result here.
        </p>
        <Link className="primary-link" to="/upload">
          Start an analysis
          <ArrowUpRight size={16} aria-hidden="true" />
        </Link>
      </section>
    );
  }

  const distributionData = Object.entries(
    analysis.fault_distribution ?? {}
  )
    .filter(([, value]) => Number.isFinite(value))
    .map(([fault, value]) => ({
      fault: formatFault(fault),
      value,
    }));

  const recommendation = analysis.maintenance_recommendation;
  const actions = Array.isArray(recommendation?.actions)
    ? recommendation.actions
    : [];

  return (
    <div className="analysis-page">
      <section className="analysis-heading">
        <div>
          <p className="eyebrow">SIGNAL ANALYSIS</p>
          <h2>Analysis results</h2>
          <p className="muted-text">
            Review the model outputs and inspection suggestions for this
            uploaded signal.
          </p>
        </div>

        <Link className="analysis-new-button" to="/upload">
          <Activity size={16} aria-hidden="true" />
          New analysis
        </Link>
      </section>

      <section className="analysis-result-hero">
        <div className="analysis-result-hero__main">
          <span className="analysis-status-pill">
            <BadgeCheck size={15} aria-hidden="true" />
            Analysis {analysis.status}
          </span>

          <p className="analysis-result-hero__label">Predicted fault class</p>
          <h3>{formatFault(analysis.predicted_fault)}</h3>

          <p className="analysis-result-hero__note">
            This is a model output, not a confirmed equipment diagnosis.
          </p>
        </div>

        <div className="analysis-result-hero__meta">
          <span>
            <strong>Machine</strong>
            {analysis.machine_id}
          </span>
          <span>
            <strong>Analysis ID</strong>
            #{analysis.analysis_id}
          </span>
          <span>
            <strong>File</strong>
            {analysis.filename}
          </span>
        </div>
      </section>

      <section className="analysis-metrics" aria-label="Analysis metrics">
        <MetricTile
          icon={Activity}
          label="Anomaly rate"
          value={
            typeof analysis.anomaly_rate === "number"
              ? `${analysis.anomaly_rate.toFixed(2)}%`
              : "Not provided"
          }
          caption="Percentage returned by the backend."
        />

        <MetricTile
          icon={Gauge}
          label="Mean anomaly score"
          value={formatNumber(analysis.mean_anomaly_score)}
          caption="Anomaly score, not a failure probability."
        />

        <MetricTile
          icon={BadgeCheck}
          label="Average confidence"
          value={formatNumber(analysis.average_confidence)}
          caption="Model output, not diagnostic certainty."
        />

        <MetricTile
          icon={Layers3}
          label="Windows analyzed"
          value={analysis.windows_analyzed.toLocaleString()}
          caption="Signal windows processed."
        />
      </section>

      <section className="analysis-content-grid">
        <article className="analysis-panel analysis-distribution">
          <div className="analysis-section-heading">
            <div className="analysis-section-heading__icon" aria-hidden="true">
              <Activity size={17} />
            </div>
            <div>
              <p className="eyebrow">MODEL OUTPUT</p>
              <h3>Fault distribution</h3>
            </div>
          </div>

          {distributionData.length === 0 ? (
            <div className="analysis-empty-chart">
              <Info size={18} aria-hidden="true" />
              <p>
                No fault distribution values were included in this
                analysis response.
              </p>
            </div>
          ) : (
            <div
              className="analysis-distribution__chart"
              style={{
                height: `${Math.max(
                  190,
                  Math.min(distributionData.length * 48 + 50, 430)
                )}px`,
              }}
            >
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={distributionData}
                  layout="vertical"
                  margin={{ top: 8, right: 18, bottom: 8, left: 8 }}
                >
                  <CartesianGrid
                    stroke="#e8edf5"
                    strokeDasharray="3 3"
                    horizontal={false}
                  />
                  <XAxis
                    type="number"
                    tick={{ fill: "#718096", fontSize: 10 }}
                    axisLine={{ stroke: "#dce4ee" }}
                    tickLine={false}
                  />
                  <YAxis
                    type="category"
                    dataKey="fault"
                    width={115}
                    tick={{ fill: "#475569", fontSize: 10 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip />
                  <Bar
                    dataKey="value"
                    name="Returned value"
                    fill="#3478f6"
                    radius={[0, 6, 6, 0]}
                    maxBarSize={23}
                  />
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}

          <p className="analysis-chart-note">
            Values are displayed as returned; the frontend does not
            calculate probabilities or health thresholds.
          </p>
        </article>

        <article className="analysis-panel analysis-recommendation">
          <div className="analysis-section-heading">
            <div className="analysis-section-heading__icon analysis-section-heading__icon--green">
              <Wrench size={17} aria-hidden="true" />
            </div>
            <div>
              <p className="eyebrow">MAINTENANCE</p>
              <h3>Inspection suggestions</h3>
            </div>
          </div>

          <div className="recommendation-priority">
            <span>Priority returned by backend</span>
            <strong>
              {recommendation?.priority || "Not provided"}
            </strong>
          </div>

          {actions.length > 0 ? (
            <ul className="recommendation-actions">
              {actions.map((action, index) => (
                <li key={index}>
                  <span className="recommendation-actions__bullet">
                    <Wrench size={13} aria-hidden="true" />
                  </span>
                  <span>{formatAction(action)}</span>
                </li>
              ))}
            </ul>
          ) : (
            <div className="recommendation-empty">
              <Info size={17} aria-hidden="true" />
              <p>No maintenance actions were provided for this result.</p>
            </div>
          )}

          <p className="recommendation-disclaimer">
            Use these as inspection suggestions, not as a definitive
            equipment diagnosis.
          </p>
        </article>
      </section>

      {analysis.disclaimer && (
        <section className="analysis-disclaimer">
          <Info size={18} aria-hidden="true" />
          <div>
            <strong>Important note</strong>
            <p>{analysis.disclaimer}</p>
          </div>
        </section>
      )}

      <section className="analysis-footer">
        <div className="analysis-footer__details">
          <span>
            <FileText size={15} aria-hidden="true" />
            {analysis.filename}
          </span>
          <span>
            <Clock3 size={15} aria-hidden="true" />
            {formatTimestamp(analysis.created_at)}
          </span>
        </div>

        <p>
          Waveform and frequency-spectrum samples are not returned by the
          current API, so they are not shown here.
        </p>

        <Link className="analysis-history-link" to="/history">
          View analysis history
          <ArrowUpRight size={15} aria-hidden="true" />
        </Link>
      </section>
    </div>
  );
}