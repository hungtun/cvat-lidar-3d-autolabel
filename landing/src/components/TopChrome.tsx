import React from 'react';
import { motion } from 'framer-motion';
import { ArrowUpRight, LogIn, Moon, Sun } from 'lucide-react';
import { BrandLogo } from './BrandLogo';
import { ThemeMode, cn } from '../lib/utils';

// The login button is shown only when a CVAT server is configured for this build.
const MICVAT_LOGIN_URL: string | undefined = import.meta.env.VITE_MICVAT_LOGIN_URL;

const CHAPTERS = [
  { idx: 0, id: 'ch-hero', num: '01', label: 'Scene' },
  { idx: 1, id: 'ch-global', num: '02', label: 'Global' },
  { idx: 2, id: 'ch-multiframe', num: '03', label: 'Multi-F' },
  { idx: 3, id: 'ch-bev', num: '04', label: '360°' },
  { idx: 4, id: 'ch-qc', num: '05', label: 'Ground' },
];

interface TopChromeProps {
  theme: ThemeMode;
  onToggleTheme: () => void;
  activeChapter: number;
  onJumpChapter: (id: string) => void;
}

export const TopChrome: React.FC<TopChromeProps> = ({
  theme,
  onToggleTheme,
  activeChapter,
  onJumpChapter,
}) => {
  return (
    <>
      {/* Subtle Architectural Registration Marks (+) at Viewport Corners */}
      <div className="pointer-events-none fixed inset-4 z-30 hidden sm:block">
        <span className="font-mono-tech absolute top-0 left-0 text-[11px] leading-none text-[var(--ink-3)] opacity-60">
          +
        </span>
        <span className="font-mono-tech absolute top-0 right-0 text-[11px] leading-none text-[var(--ink-3)] opacity-60">
          +
        </span>
        <span className="font-mono-tech absolute bottom-0 left-0 text-[11px] leading-none text-[var(--ink-3)] opacity-60">
          +
        </span>
        <span className="font-mono-tech absolute bottom-0 right-0 text-[11px] leading-none text-[var(--ink-3)] opacity-60">
          +
        </span>
      </div>

      {/* Feather-invisible radial paper aura behind top-left wordmark */}
      <div
        className="pointer-events-none fixed top-0 left-0 z-30 h-36 w-80"
        style={{
          background:
            'radial-gradient(ellipse 92% 88% at 10% 10%, var(--bg) 0%, color-mix(in srgb, var(--bg) 86%, transparent) 52%, transparent 100%)',
        }}
      />

      {/* Clean frameless top bar: Mi - CVAT wordmark + Paper/Lab + Repo + Đăng nhập (if configured) */}
      <header className="pointer-events-none fixed top-0 left-0 right-0 z-40 flex items-center justify-between px-6 py-5 sm:px-9 sm:py-6">
        <button
          type="button"
          data-interactive="true"
          onClick={() => onJumpChapter('ch-hero')}
          className="pointer-events-auto flex items-center text-[var(--ink)] transition-opacity hover:opacity-75 cursor-pointer"
          aria-label="Về đầu trang"
        >
          <BrandLogo height={15} />
        </button>

        <div data-interactive="true" className="pointer-events-auto flex items-center gap-2">
          <button
            type="button"
            onClick={onToggleTheme}
            className="vellum inline-flex items-center gap-1.5 rounded-full px-3.5 py-2 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--ink)] transition-transform active:scale-95 cursor-pointer whitespace-nowrap"
            title="Chuyển bảng màu Paper / Darkroom Lab"
          >
            {theme === 'paper' ? (
              <>
                <Sun className="h-3.5 w-3.5 text-[var(--signal)]" />
                <span>Paper</span>
              </>
            ) : (
              <>
                <Moon className="h-3.5 w-3.5 text-[var(--signal)]" />
                <span>Lab</span>
              </>
            )}
          </button>

          <a
            href="https://github.com/hungtun/cvat-lidar-3d-autolabel"
            target="_blank"
            rel="noreferrer"
            className="vellum hidden sm:inline-flex items-center gap-1 rounded-full px-3.5 py-2 font-mono-tech text-[11px] font-medium uppercase tracking-[0.06em] text-[var(--ink)] transition-colors hover:border-[var(--hairline-strong)] whitespace-nowrap"
          >
            <span>Repo</span>
            <ArrowUpRight className="h-3.5 w-3.5" />
          </a>

          {MICVAT_LOGIN_URL && (
            <a
              href={MICVAT_LOGIN_URL}
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1.5 rounded-full bg-[var(--ink)] px-4 py-2 text-[12px] font-medium text-[var(--bg)] shadow-sm transition-all hover:opacity-90 active:scale-95 whitespace-nowrap"
            >
              <LogIn className="h-3.5 w-3.5" />
              <span>Đăng nhập</span>
            </a>
          )}
        </div>
      </header>

      {/* Right-Edge Vertical Optical Index Rail (Swiss Vernier Scale 01—05) */}
      <nav
        aria-label="Chapter navigation"
        data-interactive="true"
        className="fixed top-1/2 right-5 z-40 hidden -translate-y-1/2 flex-col items-end gap-3 sm:flex sm:right-7"
      >
        {CHAPTERS.map((ch) => {
          const active = activeChapter === ch.idx;
          return (
            <button
              key={ch.id}
              type="button"
              onClick={() => onJumpChapter(ch.id)}
              className="group flex items-center gap-2 py-0.5 cursor-pointer"
            >
              <span
                className={cn(
                  'font-mono-tech text-[10.5px] font-medium uppercase tracking-[0.1em] transition-all duration-200 whitespace-nowrap',
                  active
                    ? 'opacity-100 text-[var(--signal)]'
                    : 'opacity-0 translate-x-1 text-[var(--ink-2)] group-hover:opacity-100 group-hover:translate-x-0'
                )}
              >
                {ch.num} {ch.label}
              </span>
              <span className="relative flex items-center justify-end w-7 h-3">
                <motion.span
                  animate={{
                    width: active ? 26 : 10,
                    backgroundColor: active ? 'var(--signal)' : 'var(--ink-3)',
                    opacity: active ? 1 : 0.55,
                  }}
                  transition={{ type: 'spring', stiffness: 360, damping: 28 }}
                  className="block h-[2px] rounded-full"
                />
              </span>
            </button>
          );
        })}
      </nav>
    </>
  );
};
