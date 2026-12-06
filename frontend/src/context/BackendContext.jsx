import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
} from "react";

import { getHealth } from "../services/api";

const BackendContext = createContext(null);

export function BackendProvider({ children }) {
  const [health, setHealth] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  const refresh = useCallback(async () => {
    try {
      const data = await getHealth();
      setHealth(data);
      setError(null);
      return data;
    } catch (requestError) {
      setHealth(null);
      setError(requestError);
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    refresh();
    const timer = setInterval(() => {
      if (active) refresh();
    }, 30000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [refresh]);

  const value = useMemo(
    () => ({
      health,
      loading,
      error,
      refresh,
      apiOnline: Boolean(health?.api_available),
      modelReady: Boolean(health?.model_loaded && health?.preprocessor_loaded),
    }),
    [health, loading, error, refresh],
  );

  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>;
}

export function useBackend() {
  const context = useContext(BackendContext);
  if (!context) {
    throw new Error("useBackend must be used inside a BackendProvider");
  }
  return context;
}
