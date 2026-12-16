use std::collections::HashMap;

#[derive(Debug, Clone, Default)]
pub struct SearchState {
    pub node_ref_count: HashMap<usize, usize>,
    pub cluster_locks: HashMap<usize, usize>,
    pub subgroup_nodes_count: HashMap<usize, usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_search_state_default() {
        let state = SearchState::default();
        assert!(state.node_ref_count.is_empty());
        assert!(state.cluster_locks.is_empty());
        assert!(state.subgroup_nodes_count.is_empty());
    }

    #[test]
    fn test_search_state_clone() {
        let mut state = SearchState::default();
        state.node_ref_count.insert(1, 2);
        state.cluster_locks.insert(0, 2);
        state.subgroup_nodes_count.insert(2, 3);

        let cloned = state.clone();
        assert_eq!(cloned.node_ref_count.len(), 1);
        assert_eq!(cloned.node_ref_count.get(&1), Some(&2));
        assert_eq!(cloned.cluster_locks.get(&0), Some(&2));
        assert_eq!(cloned.subgroup_nodes_count.get(&2), Some(&3));
    }
}
