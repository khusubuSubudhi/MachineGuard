import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

type ChartPoint = {
  x: number;
  y: number;
};

type SignalChartProps = {
  title: string;
  points?: ChartPoint[];
  xLabel?: string;
  yLabel?: string;
};

export default function SignalChart({
  title,
  points = [],
  xLabel = "Time",
  yLabel = "Vibration",
}: SignalChartProps) {
  return (
    <section className="signal-chart-card">
      <h3>{title}</h3>

      {points.length === 0 ? (
        <p className="muted-text">
          Chart data will appear here when it is provided by the analysis API.
        </p>
      ) : (
        <div className="signal-chart-container">
          <ResponsiveContainer width="100%" height="100%">
            <LineChart
              data={points}
              margin={{ top: 10, right: 16, bottom: 18, left: 4 }}
            >
              <CartesianGrid strokeDasharray="3 3" />
              <XAxis
                dataKey="x"
                type="number"
                label={{
                  value: xLabel,
                  position: "insideBottom",
                  offset: -10,
                }}
              />
              <YAxis
                dataKey="y"
                label={{
                  value: yLabel,
                  angle: -90,
                  position: "insideLeft",
                }}
              />
              <Tooltip />
              <Line
                type="monotone"
                dataKey="y"
                stroke="#2563eb"
                dot={false}
                isAnimationActive={false}
              />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}
    </section>
  );
}