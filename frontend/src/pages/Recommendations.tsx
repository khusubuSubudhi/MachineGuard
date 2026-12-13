import { useEffect, useState } from "react";
import { Link } from "react-router-dom";

import {
  fetchHistory,
  getApiErrorMessage,
  type HistoryRecord,
} from "../services/api";

function formatAction(action: unknown): string {
  if (typeof action === "string") {
    return action;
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

  return String(action);
}

export default function Recommendations() {
  const [latestRecord, setLatestRecord] =
    useState<HistoryRecord | null>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState("");
  const [refreshKey, setRefreshKey] = useState(0);

  useEffect(() => {
    let isMounted = true;

    async function loadLatestRecommendation() {
      setIsLoading(true);
      setError("");

      try {
        const response = await fetchHistory({ limit: 1 });

        if (isMounted) {
          setLatestRecord(response.history[0] ?? null);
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

    void loadLatestRecommendation();

    return () => {
      isMounted = false;
    };
  }, [refreshKey]);

  if (isLoading) {
    return (
      <section className="welcome-card" role="status">
        Loading the latest maintenance recommendation…
      </section>
    );
  }

  if (error) {
    return (
      <section className="welcome-card" role="alert">
        <p className="eyebrow">MAINTENANCE</p>
        <h2>Could not load recommendations</h2>
        <p>{error}</p>

        <button
          className="secondary-link"
          type="button"
          onClick={() => setRefreshKey((current) => current + 1)}
        >
          Try again
        </button>
      </section>
    );
  }

  if (!latestRecord) {
    return (
      <section className="welcome-card">
        <p className="eyebrow">MAINTENANCE</p>
        <h2>No recommendations available</h2>
        <p>
          Run an analysis first. Any recommendation returned by the
          backend will appear here.
        </p>

        <Link className="primary-link" to="/upload">
          Upload a signal file
        </Link>
      </section>
    );
  }

  const recommendation = latestRecord.maintenance_recommendation;
  const actions = Array.isArray(recommendation?.actions)
    ? recommendation.actions
    : [];

  return (
    <div className="recommendations-page">
      <section className="welcome-card">
        <p className="eyebrow">MAINTENANCE</p>
        <h2>Inspection suggestions</h2>

        <p>
          Latest analysis for <strong>{latestRecord.machine_id}</strong>
        </p>
        <p>
          File: <strong>{latestRecord.filename}</strong>
        </p>
        <p>
          Analysis status: <strong>{latestRecord.status}</strong>
        </p>

        {recommendation ? (
          <>
            <p>
              Priority:{" "}
              <strong>{recommendation.priority || "Not specified"}</strong>
            </p>

            {actions.length > 0 ? (
              <ul>
                {actions.map((action, index) => (
                  <li key={index}>{formatAction(action)}</li>
                ))}
              </ul>
            ) : (
              <p className="muted-text">
                No maintenance actions were provided.
              </p>
            )}
          </>
        ) : (
          <p className="muted-text">
            The backend did not provide a maintenance recommendation for
            this analysis.
          </p>
        )}

        <p className="muted-text">
          These are inspection suggestions based on the analyzed signal,
          not a definitive equipment diagnosis.
        </p>
      </section>

      <button
        className="secondary-link"
        type="button"
        onClick={() => setRefreshKey((current) => current + 1)}
      >
        Refresh recommendation
      </button>
    </div>
  );
}