type HealthCardProps = {
  label: string;
  value: string | number;
  helperText?: string;
  tone?: "neutral" | "healthy" | "warning" | "critical";
};

export default function HealthCard({
  label,
  value,
  helperText,
  tone = "neutral",
}: HealthCardProps) {
  return (
    <section className={`health-card health-card--${tone}`}>
      <p className="health-card__label">{label}</p>
      <p className="health-card__value">{value}</p>

      {helperText && (
        <p className="health-card__helper">{helperText}</p>
      )}
    </section>
  );
}