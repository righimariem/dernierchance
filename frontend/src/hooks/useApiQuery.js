import { useCallback, useEffect, useRef, useState } from "react";

export default function useApiQuery(fetcher, { immediate = true } = {}) {
  const [data, setData] = useState(null);
  const [error, setError] = useState(null);
  const [loading, setLoading] = useState(immediate);
  const [refreshing, setRefreshing] = useState(false);
  const mounted = useRef(true);
  const fetcherRef = useRef(fetcher);
  fetcherRef.current = fetcher;

  const load = useCallback(async ({ silent = false } = {}) => {
    if (silent) {
      setRefreshing(true);
    } else {
      setLoading(true);
    }
    try {
      const result = await fetcherRef.current();
      if (mounted.current) {
        setData(result);
        setError(null);
      }
      return result;
    } catch (requestError) {
      if (mounted.current) {
        setError(requestError);
      }
      return null;
    } finally {
      if (mounted.current) {
        setLoading(false);
        setRefreshing(false);
      }
    }
  }, []);

  useEffect(() => {
    mounted.current = true;
    if (immediate) {
      load();
    }
    return () => {
      mounted.current = false;
    };
  }, [immediate, load]);

  return { data, error, loading, refreshing, reload: load, setData };
}
