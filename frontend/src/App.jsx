import { Navigate, Route, Routes } from "react-router-dom";

import { BackendProvider } from "./context/BackendContext";
import Layout from "./components/Layout";
import Dashboard from "./pages/Dashboard";
import History from "./pages/History";
import Performance from "./pages/Performance";
import Predict from "./pages/Predict";

export default function App() {
  return (
    <BackendProvider>
      <Routes>
        <Route element={<Layout />}>
          <Route path="/" element={<Dashboard />} />
          <Route path="/predict" element={<Predict />} />
          <Route path="/performance" element={<Performance />} />
          <Route path="/history" element={<History />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Route>
      </Routes>
    </BackendProvider>
  );
}
