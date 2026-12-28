import { useEffect, useState } from "react";
import { NavLink, Outlet } from "react-router-dom";
import {
  BookOpenCheck,
  FileText,
  LayoutDashboard,
  Menu,
  MessageSquare,
  MessageSquareQuote,
  X,
} from "lucide-react";
import { fetchReadiness } from "../api/health";

const NAV_ITEMS = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard, end: true },
  { to: "/documents", label: "Documents", icon: FileText, end: false },
  { to: "/ask", label: "Ask Questions", icon: MessageSquareQuote, end: false },
  { to: "/conversations", label: "Conversations", icon: MessageSquare, end: false },
] as const;

type BackendState = "checking" | "ready" | "not_ready" | "unreachable";

export function AppLayout() {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [backendState, setBackendState] = useState<BackendState>("checking");

  useEffect(() => {
    let active = true;
    fetchReadiness()
      .then((res) => {
        if (!active) return;
        setBackendState(res.status === "ready" ? "ready" : "not_ready");
      })
      .catch(() => {
        if (!active) return;
        setBackendState("unreachable");
      });
    return () => {
      active = false;
    };
  }, []);

  const statusMeta: Record<BackendState, { label: string; dotClass: string }> = {
    checking: { label: "Checking backend...", dotClass: "bg-slate-400" },
    ready: { label: "Backend ready", dotClass: "bg-emerald-500" },
    not_ready: { label: "Backend degraded", dotClass: "bg-amber-500" },
    unreachable: { label: "Backend offline", dotClass: "bg-rose-500" },
  };

  const renderNavLinks = (onNavigate?: () => void) => (
    <nav aria-label="Primary navigation" className="flex flex-col gap-1">
      {NAV_ITEMS.map(({ to, label, icon: Icon, end }) => (
        <NavLink
          key={to}
          to={to}
          end={end}
          onClick={onNavigate}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition ${
              isActive
                ? "bg-indigo-50 text-indigo-700"
                : "text-slate-600 hover:bg-slate-100 hover:text-slate-900"
            }`
          }
        >
          <Icon className="h-4.5 w-4.5 shrink-0" aria-hidden="true" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  );

  return (
    <div className="min-h-screen bg-slate-50 text-slate-900 lg:flex">
      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:sticky lg:top-0 lg:flex lg:h-screen lg:w-64 lg:shrink-0 lg:flex-col lg:border-r lg:border-slate-200 lg:bg-white">
        <div className="flex items-center gap-2.5 border-b border-slate-200 px-5 py-4">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-indigo-600 text-white shadow-xs">
            <BookOpenCheck className="h-5 w-5" aria-hidden="true" />
          </div>
          <div className="min-w-0">
            <p className="truncate text-sm font-bold tracking-tight text-slate-900">
              DocQA Citations
            </p>
            <p className="truncate text-xs text-slate-500">Grounded Research</p>
          </div>
        </div>

        <div className="flex-1 overflow-y-auto px-3 py-4">{renderNavLinks()}</div>

        <div className="border-t border-slate-200 px-4 py-3.5">
          <div className="flex items-center gap-2 text-xs text-slate-600">
            <span
              className={`h-2 w-2 rounded-full ${statusMeta[backendState].dotClass}`}
              aria-hidden="true"
            />
            <span>{statusMeta[backendState].label}</span>
          </div>
        </div>
      </aside>

      {/* Mobile & tablet top header */}
      <div className="sticky top-0 z-30 flex items-center justify-between border-b border-slate-200 bg-white px-4 py-3 lg:hidden">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-indigo-600 text-white">
            <BookOpenCheck className="h-4.5 w-4.5" aria-hidden="true" />
          </div>
          <span className="text-sm font-bold text-slate-900">DocQA Citations</span>
        </div>
        <button
          type="button"
          onClick={() => setMobileMenuOpen((open) => !open)}
          aria-expanded={mobileMenuOpen}
          aria-label="Toggle navigation menu"
          className="rounded-lg border border-slate-200 p-2 text-slate-600 hover:bg-slate-100"
        >
          {mobileMenuOpen ? (
            <X className="h-5 w-5" aria-hidden="true" />
          ) : (
            <Menu className="h-5 w-5" aria-hidden="true" />
          )}
        </button>
      </div>

      {/* Mobile drawer */}
      {mobileMenuOpen && (
        <div className="border-b border-slate-200 bg-white px-4 py-3 lg:hidden">
          {renderNavLinks(() => setMobileMenuOpen(false))}
          <div className="mt-3 flex items-center gap-2 border-t border-slate-100 pt-3 text-xs text-slate-600">
            <span
              className={`h-2 w-2 rounded-full ${statusMeta[backendState].dotClass}`}
              aria-hidden="true"
            />
            <span>{statusMeta[backendState].label}</span>
          </div>
        </div>
      )}

      {/* Main content area */}
      <main className="min-w-0 flex-1">
        <div className="mx-auto max-w-6xl px-4 py-6 sm:px-6 lg:px-8 lg:py-8">
          <Outlet />
        </div>
      </main>
    </div>
  );
}
