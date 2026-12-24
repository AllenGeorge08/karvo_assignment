import type { MeasurementSource } from '../api/types';

const LABELS: Record<MeasurementSource, string> = {
  vision_estimated: 'Vision estimate',
  user_measured: 'User measured',
  user_corrected: 'User corrected',
};

const COMPACT_LABELS: Record<MeasurementSource, string> = {
  vision_estimated: 'Estimate',
  user_measured: 'Measured',
  user_corrected: 'Corrected',
};

const TITLES: Record<MeasurementSource, string> = {
  vision_estimated: 'Unverified visual estimate — must be confirmed by the user before calibration.',
  user_measured: 'Value explicitly supplied/confirmed by the user as a measurement.',
  user_corrected: 'Value explicitly edited/corrected by the user.',
};

export function ProvenanceBadge({
  source,
  compact = false,
}: {
  source: MeasurementSource;
  compact?: boolean;
}) {
  return (
    <span
      className={`badge badge--${source}${compact ? ' badge--compact' : ''}`}
      title={TITLES[source]}
      data-provenance={source}
    >
      {compact ? COMPACT_LABELS[source] : LABELS[source]}
    </span>
  );
}

export function provenanceLabel(source: MeasurementSource): string {
  return LABELS[source];
}

export function isUserSource(source: MeasurementSource): boolean {
  return source === 'user_measured' || source === 'user_corrected';
}
