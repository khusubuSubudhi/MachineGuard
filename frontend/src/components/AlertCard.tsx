type AlertCardProps = {
  machineId: string;
  status: string;
  faultClass?: string | null;
  anomalyScore?: number | null;
  timestamp?: string;
  explanation?: string[];
  onView?: () => void;
};

export default function AlertCard({
  machineId,
  status,
  faultClass,
  anomalyScore,
  timestamp,
  explanation = [],
  onView,
}: AlertCardProps) {
  const statusClass = status
    .toLowerCase()
    .replace(/[^a-z0-9_-]/g, "-");

  const formattedTime = timestamp
    ? new Date(timestamp).toLocaleString()
    : "Time unavailable";

  return (
    <article
      className={`alert-card alert-card--${statusClass}`}
      aria-label={`Analysis for ${machineId}: ${status}`}
    >
      <div className="alert-card__header">
        <div>
          <p className="alert-card__machine">{machineId}</p>
          <p className="alert-card__time">{formattedTime}</p>
        </div>

        <span className="alert-card__status">{status}</span>
      </div>

      {faultClass && (
        <p className="alert-card__fault">
          Fault class: <strong>{faultClass}</strong>
        </p>
      )}

      {typeof anomalyScore === "number" && (
        <p className="alert-card__score">
          Anomaly score: <strong>{anomalyScore.toFixed(3)}</strong>
        </p>
      )}

      {explanation.length > 0 && (
        <ul className="alert-card__explanation">
          {explanation.slice(0, 2).map((item, index) => (
            <li key={`${item}-${index}`}>{item}</li>
          ))}
        </ul>
      )}

      {onView && (
        <button
          className="alert-card__button"
          type="button"
          onClick={onView}
        >
          View analysis
        </button>
      )}
    </article>
  );
}