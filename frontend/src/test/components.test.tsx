import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';
import { CalibrationPanel } from '../components/CalibrationPanel';
import { DimensionStrip } from '../components/DimensionStrip';
import { FloorPlan } from '../components/FloorPlan';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import { ReferenceCalibrationPanel } from '../components/ReferenceCalibrationPanel';
import type {
  EstimatedRoomDimensions,
  RoomDetail,
  RoomDimensions,
  RoomEstimationResult,
  RoomScene,
} from '../api/types';
import type { SceneBounds } from '../lib/scene';

const bounds: SceneBounds = { widthM: 3.048, heightM: 2.4384, lengthM: 6.096 };

const dimensions: RoomDimensions = {
  width: { value_m: 3.048, source: 'user_measured', note: null },
  length: { value_m: 6.096, source: 'user_measured', note: null },
  height: { value_m: 2.4384, source: 'user_measured', note: null },
};

const scene: RoomScene = {
  room_id: 'demo-room',
  dimensions,
  reference_measurement: null,
  wall_textures: {},
  glb: { relative_path: 'scene/room.glb', url: '/demo/room.glb' },
  glb_size_bytes: 4996,
  generated_at: '2026-12-24T12:43:33.557138Z',
  warnings: [],
};

const room: RoomDetail = {
  room_id: 'demo-room',
  status: 'ready',
  stages: [],
  warnings: [],
  error: null,
  updated_at: '2026-12-24T12:43:33.557138Z',
  created_at: '2026-12-24T12:43:33.557138Z',
  scene,
};

describe('FloorPlan', () => {
  it('derives dimensions from GLB bounds when available', () => {
    render(<FloorPlan bounds={bounds} sceneDimensions={dimensions} />);
    expect(screen.getByTestId('floorplan-width-label').textContent).toBe('10.00 ft (X)');
    expect(screen.getByTestId('floorplan-length-label').textContent).toBe('20.00 ft (Z)');
    expect(screen.getByText(/derived from GLB bounds/)).toBeInTheDocument();
  });

  it('falls back to scene metadata dimensions', () => {
    render(<FloorPlan bounds={null} sceneDimensions={dimensions} />);
    expect(screen.getByTestId('floorplan-width-label').textContent).toBe('10.00 ft (X)');
    expect(screen.getByText(/from scene metadata/)).toBeInTheDocument();
  });

  it('previews valid draft dimensions while marking the GLB unchanged', () => {
    render(
      <FloorPlan
        bounds={bounds}
        sceneDimensions={dimensions}
        draftPreview={{
          valuesMeters: { width: 3.6576, length: 7.3152 },
          sources: { width: 'user_corrected', length: 'user_corrected' },
        }}
      />,
    );
    expect(screen.getByTestId('floorplan-width-label').textContent).toBe('12.00 ft (X)');
    expect(screen.getByTestId('floorplan-length-label').textContent).toBe('24.00 ft (Z)');
    expect(screen.getByText(/draft preview · GLB unchanged/)).toBeInTheDocument();
    expect(screen.getByTestId('floorplan-draft-notice')).toBeInTheDocument();
  });
});

describe('DimensionStrip', () => {
  it('shows feet values and provenance badges', () => {
    render(<DimensionStrip sceneDimensions={dimensions} bounds={bounds} />);
    expect(screen.getByText('10.00 ft')).toBeInTheDocument();
    expect(screen.getByText('20.00 ft')).toBeInTheDocument();
    expect(screen.getByText('8.00 ft')).toBeInTheDocument();
    expect(screen.getAllByText('Measured').length).toBe(3);
    expect(document.querySelectorAll('[data-provenance="user_measured"]').length).toBe(3);
  });

  it('flags mismatch between GLB bounds and metadata', () => {
    const mismatched = { ...bounds, widthM: 4.0 };
    render(<DimensionStrip sceneDimensions={dimensions} bounds={mismatched} />);
    expect(screen.getByText(/GLB bounds differ/)).toBeInTheDocument();
  });

  it('shows draft values with draft provenance and marks the GLB unchanged', () => {
    render(
      <DimensionStrip
        sceneDimensions={dimensions}
        bounds={bounds}
        draftPreview={{
          valuesMeters: { width: 3.6576, height: 2.7432 },
          sources: { width: 'user_corrected', height: 'user_measured' },
        }}
      />,
    );
    expect(screen.getByText('12.00 ft')).toBeInTheDocument();
    expect(screen.getByText('9.00 ft')).toBeInTheDocument();
    expect(screen.getByText('20.00 ft')).toBeInTheDocument();
    expect(screen.getByText(/draft preview · GLB unchanged/)).toBeInTheDocument();
    expect(screen.getByTestId('dimension-draft-notice')).toBeInTheDocument();
    expect(document.querySelectorAll('[data-provenance="user_corrected"]').length).toBe(1);
    expect(document.querySelectorAll('[data-provenance="user_measured"]').length).toBe(2);
  });
});

describe('ProvenanceBadge', () => {
  it('distinguishes all three provenance sources', () => {
    const { container } = render(
      <div>
        <ProvenanceBadge source="vision_estimated" />
        <ProvenanceBadge source="user_measured" />
        <ProvenanceBadge source="user_corrected" />
      </div>,
    );
    expect(screen.getByText('Vision estimate')).toHaveAttribute('data-provenance', 'vision_estimated');
    expect(screen.getByText('User measured')).toHaveAttribute('data-provenance', 'user_measured');
    expect(screen.getByText('User corrected')).toHaveAttribute('data-provenance', 'user_corrected');
    expect(container.querySelectorAll('[data-provenance]').length).toBe(3);
  });
});

describe('CalibrationPanel', () => {
  it('prefills from scene metadata and validates a user-corrected draft', () => {
    render(<CalibrationPanel room={room} scene={scene} mode="demo" />);
    expect((screen.getByTestId('draft-width') as HTMLInputElement).value).toBe('10');
    expect((screen.getByTestId('draft-length') as HTMLInputElement).value).toBe('20');
    expect((screen.getByTestId('draft-height') as HTMLInputElement).value).toBe('8');

    fireEvent.change(screen.getByTestId('draft-width'), { target: { value: '12' } });
    fireEvent.click(screen.getByTestId('validate-calibration'));

    const valid = screen.getByTestId('calibration-valid');
    const payload = JSON.parse(valid.querySelector('pre')?.textContent ?? '{}');
    expect(payload.dimensions.width.value_m).toBeCloseTo(3.6576, 6);
    expect(payload.dimensions.width.source).toBe('user_corrected');
    expect(payload.dimensions.length.value_m).toBeCloseTo(6.096, 6);
    expect(payload.dimensions.length.source).toBe('user_measured');
    expect(within(valid).getByText(/not saved/i)).toBeInTheDocument();
  });

  it('applies a reference-panel estimate seed as explicit user_corrected values', () => {
    const seedDimensions: EstimatedRoomDimensions = {
      width: { value_m: 4, source: 'vision_estimated', uncertainty_m: 0.1, verified: false },
      length: { value_m: 5, source: 'vision_estimated', uncertainty_m: 0.2, verified: false },
      height: { value_m: 2.5, source: 'vision_estimated', uncertainty_m: 0.05, verified: false },
    };
    const onSeedApplied = vi.fn();
    render(
      <CalibrationPanel
        room={room}
        scene={scene}
        mode="live"
        estimateToApply={{ dimensions: seedDimensions, nonce: 7 }}
        onEstimateSeedApplied={onSeedApplied}
      />,
    );

    const width = screen.getByTestId('draft-width') as HTMLInputElement;
    const source = screen.getByLabelText('Width (X) provenance') as HTMLSelectElement;
    expect(Number(width.value)).toBeCloseTo(13.1234, 3);
    expect(source.value).toBe('user_corrected');
    expect(onSeedApplied).toHaveBeenCalledWith(7);
  });
});

describe('ReferenceCalibrationPanel', () => {
  const frame = {
    frame_id: 'frame_0001',
    timestamp_s: 0.5,
    image: {
      relative_path: 'frames/frame_0001.jpg',
      url: '/api/rooms/room-1/assets/frames/frame_0001.jpg',
    },
    width: 640,
    height: 360,
    blur_score: 40,
  };

  const estimateDimensions: EstimatedRoomDimensions = {
    width: { value_m: 3.048, source: 'vision_estimated', uncertainty_m: 0.1524, verified: false },
    length: { value_m: 6.096, source: 'vision_estimated', uncertainty_m: 0.3048, verified: false },
    height: { value_m: 2.4384, source: 'vision_estimated', uncertainty_m: 0.0762, verified: false },
  };

  const estimation: RoomEstimationResult = {
    room_id: 'room-1',
    available: true,
    dimensions: estimateDimensions,
    scale_calibration: null,
    planes: [],
    points_total: 20,
    points_used: 12,
    warnings: [],
    error: null,
  };

  it('shows estimated dimensions in feet with unverified labeling and applies via callback', () => {
    const onUseEstimateInCalibration = vi.fn();
    render(
      <ReferenceCalibrationPanel
        frames={[frame]}
        selectedFrameIds={new Set([frame.frame_id])}
        room={{
          ...room,
          room_estimation: estimation,
          reference_calibration: {
            frame_id: 'frame_0001',
            point_a: { x_px: 10, y_px: 20 },
            point_b: { x_px: 110, y_px: 20 },
            known_length_m: 0.9144,
            source: 'user_measured',
            label: 'Door width',
          },
        }}
        mode="live"
        onUseEstimateInCalibration={onUseEstimateInCalibration}
      />,
    );

    const estimateCard = screen.getByTestId('reference-estimate');
    expect(within(estimateCard).getByText(/unverified visual estimate/i)).toBeInTheDocument();
    expect(within(estimateCard).getByText('10.00 ft')).toBeInTheDocument();
    expect(within(estimateCard).getByText('20.00 ft')).toBeInTheDocument();
    expect(within(estimateCard).getByText('8.00 ft')).toBeInTheDocument();
    expect(within(estimateCard).getByText(/± 0.50 ft/)).toBeInTheDocument();
    expect(within(estimateCard).getByText(/never satisfy/i)).toBeInTheDocument();
    expect(screen.getByTestId('persisted-reference')).toHaveTextContent('3.00 ft');

    fireEvent.click(screen.getByTestId('use-reference-estimate'));
    expect(onUseEstimateInCalibration).toHaveBeenCalledWith(estimateDimensions);
  });

  it('reports an unavailable 200 estimation result without treating it as an HTTP failure', () => {
    render(
      <ReferenceCalibrationPanel
        frames={[frame]}
        selectedFrameIds={new Set([frame.frame_id])}
        room={{
          ...room,
          room_estimation: {
            ...estimation,
            available: false,
            dimensions: null,
            error: 'Insufficient planar support',
          },
        }}
        mode="live"
      />,
    );
    expect(screen.getByTestId('reference-estimate-unavailable')).toHaveTextContent(
      'Insufficient planar support',
    );
  });
});
