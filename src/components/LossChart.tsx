import type { LossPoint } from '../types';

interface LossChartProps {
  points: LossPoint[];
  height?: number;
}

export function LossChart({ points, height = 210 }: LossChartProps) {
  const width = 620;
  const padLeft = 48;
  const padRight = 18;
  const padTop = 18;
  const padBottom = 30;
  const innerW = width - padLeft - padRight;
  const innerH = height - padTop - padBottom;

  if (points.length === 0) {
    return (
      <div
        style={{ height }}
        className="w-full rounded-lg border border-dashed border-slate-300 bg-slate-50 flex items-center justify-center text-sm text-slate-500 px-4 text-center"
      >
        Start training to watch your model&apos;s train loss &amp; held-out validation loss drop live.
      </div>
    );
  }

  const maxStep = Math.max(1, ...points.map((p) => p.step));
  const minStep = Math.min(...points.map((p) => p.step));
  const stepSpan = Math.max(1, maxStep - minStep);

  const valPoints = points.filter((p) => typeof p.valLoss === 'number');
  const allLosses = [
    ...points.map((p) => p.loss),
    ...valPoints.map((p) => p.valLoss as number),
  ];
  const rawMaxLoss = Math.max(...allLosses, 0.5);
  const rawMinLoss = Math.min(...allLosses, 0);
  const maxLoss = Math.ceil(rawMaxLoss * 1.1 * 10) / 10;
  const minLoss = Math.max(0, Math.floor(rawMinLoss * 0.9 * 10) / 10);
  const lossSpan = Math.max(0.2, maxLoss - minLoss);

  const xOf = (step: number) => padLeft + ((step - minStep) / stepSpan) * innerW;
  const yOf = (loss: number) => padTop + innerH - ((loss - minLoss) / lossSpan) * innerH;

  const polyline = points.map((p) => `${xOf(p.step).toFixed(1)},${yOf(p.loss).toFixed(1)}`).join(' ');
  const valPolyline = valPoints
    .map((p) => `${xOf(p.step).toFixed(1)},${yOf(p.valLoss as number).toFixed(1)}`)
    .join(' ');
  const area =
    `M ${xOf(points[0].step).toFixed(1)},${(padTop + innerH).toFixed(1)} ` +
    points.map((p) => `L ${xOf(p.step).toFixed(1)},${yOf(p.loss).toFixed(1)}`).join(' ') +
    ` L ${xOf(points[points.length - 1].step).toFixed(1)},${(padTop + innerH).toFixed(1)} Z`;

  const yTicks = [0, 0.25, 0.5, 0.75, 1].map((t) => minLoss + t * lossSpan);
  const latest = points[points.length - 1];
  const latestVal = valPoints[valPoints.length - 1];

  return (
    <div className="w-full space-y-1.5">
      <div className="flex items-center justify-end gap-4 text-[11px] font-medium text-slate-600 pr-2">
        <span className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full bg-blue-600" aria-hidden="true" />
          Train Loss ({latest.loss.toFixed(3)})
        </span>
        {latestVal && typeof latestVal.valLoss === 'number' && (
          <span className="inline-flex items-center gap-1.5">
            <span className="h-2 w-2 rounded-full bg-amber-500" aria-hidden="true" />
            Val Loss ({latestVal.valLoss.toFixed(3)})
          </span>
        )}
      </div>

      <div className="w-full overflow-x-auto">
        <svg
          viewBox={`0 0 ${width} ${height}`}
          className="w-full h-auto block"
          role="img"
          aria-label={`Loss curve showing train loss ${latest.loss.toFixed(3)}${
            latestVal && typeof latestVal.valLoss === 'number'
              ? ` and validation loss ${latestVal.valLoss.toFixed(3)}`
              : ''
          }`}
        >
          <defs>
            <linearGradient id="lossFill" x1="0" y1="0" x2="0" y2="1">
              <stop offset="0%" stopColor="#2563eb" stopOpacity="0.16" />
              <stop offset="100%" stopColor="#2563eb" stopOpacity="0.01" />
            </linearGradient>
          </defs>

          {yTicks.map((tick, idx) => {
            const y = yOf(tick);
            return (
              <g key={idx}>
                <line
                  x1={padLeft}
                  x2={width - padRight}
                  y1={y}
                  y2={y}
                  stroke="#e2e8f0"
                  strokeWidth="1"
                />
                <text
                  x={padLeft - 8}
                  y={y + 4}
                  textAnchor="end"
                  className="fill-slate-500 text-[10px] font-mono tabular-nums"
                >
                  {tick.toFixed(1)}
                </text>
              </g>
            );
          })}

          <path d={area} fill="url(#lossFill)" />
          <polyline
            fill="none"
            stroke="#2563eb"
            strokeWidth="2.5"
            strokeLinecap="round"
            strokeLinejoin="round"
            points={polyline}
          />

          {valPoints.length >= 2 && (
            <polyline
              fill="none"
              stroke="#f59e0b"
              strokeWidth="2.2"
              strokeDasharray="5 4"
              strokeLinecap="round"
              strokeLinejoin="round"
              points={valPolyline}
            />
          )}

          <circle
            cx={xOf(latest.step)}
            cy={yOf(latest.loss)}
            r="4"
            fill="#2563eb"
            stroke="#ffffff"
            strokeWidth="2"
          />

          {latestVal && typeof latestVal.valLoss === 'number' && (
            <circle
              cx={xOf(latestVal.step)}
              cy={yOf(latestVal.valLoss)}
              r="4"
              fill="#f59e0b"
              stroke="#ffffff"
              strokeWidth="2"
            />
          )}

          <text
            x={padLeft}
            y={height - 8}
            textAnchor="start"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            Step {minStep}
          </text>
          <text
            x={width - padRight}
            y={height - 8}
            textAnchor="end"
            className="fill-slate-500 text-[10px] font-mono tabular-nums"
          >
            Step {maxStep}
          </text>
        </svg>
      </div>
    </div>
  );
}
