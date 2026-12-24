import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';
import { CalibrationPanel } from '../components/CalibrationPanel';
import { DimensionStrip } from '../components/DimensionStrip';
import { FloorPlan } from '../components/FloorPlan';
import { ProvenanceBadge } from '../components/ProvenanceBadge';
import type { RoomDetail, RoomDimensions, RoomScene } from '../api/types';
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
});
