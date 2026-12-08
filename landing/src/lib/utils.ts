import { clsx, type ClassValue } from 'clsx';
import { twMerge } from 'tailwind-merge';

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

export type ThemeMode = 'paper' | 'lab';

export interface CanvasPalette {
  bg: string;
  bgTint: string;
  grid: string;
  ring: string;
  ringText: string;
  groundDot: [number, number, number];
  laneDot: [number, number, number];
  envDot: [number, number, number];
  treeDot: [number, number, number];
  ink: string;
  inkMuted: string;
  signal: string;
  signalRgb: [number, number, number];
  cobalt: string;
  cobaltRgb: [number, number, number];
  sage: string;
  sageRgb: [number, number, number];
  ochre: string;
  ochreRgb: [number, number, number];
  chipBg: string;
  chipBorder: string;
  chipText: string;
  planeFill: string;
}

export const CANVAS_PALETTES: Record<ThemeMode, CanvasPalette> = {
  paper: {
    bg: '#F4F1EA',
    bgTint: 'rgba(217, 78, 40, 0.032)',
    grid: 'rgba(24, 24, 22, 0.048)',
    ring: 'rgba(24, 24, 22, 0.11)',
    ringText: 'rgba(17, 17, 15, 0.56)',
    groundDot: [74, 71, 64],
    laneDot: [22, 22, 19],
    envDot: [100, 96, 88],
    treeDot: [38, 88, 72],
    ink: '#11110F',
    inkMuted: '#4E4B43',
    signal: '#C93F1A',
    signalRgb: [201, 63, 26],
    cobalt: '#16407A',
    cobaltRgb: [22, 64, 122],
    sage: '#1E5948',
    sageRgb: [30, 89, 72],
    ochre: '#8C5508',
    ochreRgb: [140, 85, 8],
    chipBg: 'rgba(251, 249, 244, 0.96)',
    chipBorder: 'rgba(17, 17, 15, 0.26)',
    chipText: '#11110F',
    planeFill: 'rgba(43, 106, 88, 0.055)',
  },
  lab: {
    bg: '#161513',
    bgTint: 'rgba(235, 102, 64, 0.055)',
    grid: 'rgba(241, 237, 228, 0.042)',
    ring: 'rgba(241, 237, 228, 0.10)',
    ringText: 'rgba(247, 244, 236, 0.54)',
    groundDot: [152, 146, 134],
    laneDot: [240, 235, 224],
    envDot: [130, 125, 115],
    treeDot: [98, 174, 148],
    ink: '#F7F4EC',
    inkMuted: '#B8B2A5',
    signal: '#F06E48',
    signalRgb: [240, 110, 72],
    cobalt: '#7BAAF0',
    cobaltRgb: [123, 170, 240],
    sage: '#64B89E',
    sageRgb: [100, 184, 158],
    ochre: '#E8AC4E',
    ochreRgb: [232, 172, 78],
    chipBg: 'rgba(24, 22, 19, 0.95)',
    chipBorder: 'rgba(247, 244, 236, 0.28)',
    chipText: '#F7F4EC',
    planeFill: 'rgba(88, 166, 142, 0.065)',
  },
};
