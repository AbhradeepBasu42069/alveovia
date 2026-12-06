import { BrowserRouter, Routes, Route, Navigate } from "react-router-dom";
import LandingPage from "./pages/LandingPage";
import LoginPage from "./pages/LoginPage";
import OnboardingPage from "./pages/OnboardingPage";
import RoutePage from "./pages/RoutePage";
import ForecastPage from "./pages/ForecastPage";
import LungTwinPage from "./pages/LungTwinPage";
import ProjectDocsPage from "./pages/ProjectDocsPage";
import AppShell from "./layouts/AppShell";
import { useAppStore } from "./store/useAppStore";

function OnboardingGuard({ children }: { children: React.ReactNode }) {
  const onboardingComplete = useAppStore((s) => s.onboardingComplete);
  if (!onboardingComplete) return <Navigate to="/onboarding" replace />;
  return <>{children}</>;
}

export default function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<LandingPage />} />
        <Route path="/login" element={<LoginPage />} />
        <Route path="/onboarding" element={<OnboardingPage />} />
        <Route path="/docs" element={<ProjectDocsPage />} />
        <Route path="/app" element={<AppShell />}>
          <Route index element={<Navigate to="route" replace />} />
          <Route path="route" element={<OnboardingGuard><RoutePage /></OnboardingGuard>} />
          <Route path="lung-twin" element={<OnboardingGuard><LungTwinPage /></OnboardingGuard>} />
          <Route path="forecast" element={<OnboardingGuard><ForecastPage /></OnboardingGuard>} />
          <Route path="results" element={<OnboardingGuard><div /></OnboardingGuard>} />
        </Route>
        <Route path="*" element={<Navigate to="/" replace />} />
      </Routes>
    </BrowserRouter>
  );
}
