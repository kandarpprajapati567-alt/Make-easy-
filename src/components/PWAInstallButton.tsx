import { useState } from 'react';
import { createPortal } from 'react-dom';
import { Download, X } from 'lucide-react';
import { usePWAInstall } from '../hooks/usePWAInstall';

export function PWAInstallButton() {
  const { isInstallable, isInstalled, isIOS, isInIframe, install } = usePWAInstall();
  const [showGuide, setShowGuide] = useState(false);

  if (isInstalled) {
    return null;
  }

  const handleClick = async () => {
    if (isInstallable) {
      await install();
      return;
    }
    setShowGuide(true);
  };

  return (
    <>
      <button
        type="button"
        onClick={handleClick}
        className="inline-flex items-center gap-1.5 rounded-lg border border-slate-200 bg-white px-3 py-2 text-xs font-semibold text-slate-700 hover:bg-slate-50 hover:text-slate-900 transition-colors whitespace-nowrap shrink-0"
      >
        <Download className="h-3.5 w-3.5" aria-hidden="true" />
        <span className="hidden sm:inline">Install App</span>
        <span className="sm:hidden">Install</span>
      </button>

      {showGuide &&
        createPortal(
          <div
            className="fixed inset-0 z-50 flex items-center justify-center bg-slate-900/45 p-4"
            role="dialog"
            aria-modal="true"
            aria-labelledby="install-guide-title"
            onClick={() => setShowGuide(false)}
          >
            <div
              className="w-full max-w-sm rounded-2xl bg-white p-5 border border-slate-200 shadow-xl space-y-3"
              onClick={(e) => e.stopPropagation()}
            >
              <div className="flex items-start justify-between gap-3">
                <h2
                  id="install-guide-title"
                  className="text-base font-bold text-slate-900"
                  style={{ fontFamily: 'var(--font-display)' }}
                >
                  Install ModelFoundry
                </h2>
                <button
                  type="button"
                  onClick={() => setShowGuide(false)}
                  aria-label="Close install instructions"
                  className="rounded-lg p-1 text-slate-400 hover:bg-slate-100 hover:text-slate-700"
                >
                  <X className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>

              {isIOS ? (
                <div className="space-y-2 text-sm text-slate-600 leading-relaxed">
                  <p>1. Open this app directly in Safari (outside any preview frame).</p>
                  <p>
                    2. Tap the <strong className="text-slate-900">Share</strong> button in the toolbar.
                  </p>
                  <p>
                    3. Scroll down and tap <strong className="text-slate-900">Add to Home Screen</strong>.
                  </p>
                </div>
              ) : isInIframe ? (
                <div className="space-y-2 text-sm text-slate-600 leading-relaxed">
                  <p>
                    Browsers block app install prompts inside preview frames. Open the live app URL
                    directly in its own Chrome or Edge tab, then tap{' '}
                    <strong className="text-slate-900">Install App</strong> or use the browser menu
                    → <strong className="text-slate-900">Install app / Add to Home Screen</strong>.
                  </p>
                </div>
              ) : (
                <div className="space-y-2 text-sm text-slate-600 leading-relaxed">
                  <p>
                    1. Open the browser menu (three dots) or look for the install icon in the address
                    bar.
                  </p>
                  <p>
                    2. Select <strong className="text-slate-900">Install ModelFoundry</strong> (or{' '}
                    <strong className="text-slate-900">Add to Home Screen</strong> on mobile).
                  </p>
                  <p className="text-xs text-slate-500">
                    Tip: If you already installed it, launch ModelFoundry from your home screen or apps list.
                  </p>
                </div>
              )}

              <button
                type="button"
                onClick={() => setShowGuide(false)}
                className="w-full rounded-lg bg-slate-900 py-2 text-sm font-semibold text-white hover:bg-slate-800 transition-colors"
              >
                Got it
              </button>
            </div>
          </div>,
          document.body
        )}
    </>
  );
}
