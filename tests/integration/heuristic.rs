use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::path::PathBuf;
use tempfile::NamedTempFile;
use tcops::{
    cli::{Cli, SolverMode},
    common::solution::{Solution, SolutionStatus},
    parser::load_instance,
    solvers::tcops::heuristic::solve,
};

fn assert_valid_solution(solution: &Solution) {
    let instance = solution.instance;
    let depots: HashSet<usize> = instance
        .vehicles
        .iter()
        .flat_map(|v| [v.start_node_id, v.end_node_id])
        .collect();

    let mut client_counts: HashMap<usize, usize> = HashMap::new();
    let mut recomputed_total_cost = 0.0;

    for route in &solution.routes {
        let v = &instance.vehicles[route.vehicle_id];
        if route.path.len() == 1 {
            assert_eq!(route.path[0], v.start_node_id);
            assert!(route.cost.abs() <= 1e-6, "Idle vehicle {} has non-zero cost {}", route.vehicle_id, route.cost);
            continue;
        }

        assert!(route.path.len() >= 2, "Route must contain origin and destination");
        assert_eq!(route.path.first(), Some(&v.start_node_id));
        assert_eq!(route.path.last(), Some(&v.end_node_id));

        let mut recomputed_cost = 0.0;
        for i in 0..(route.path.len() - 1) {
            recomputed_cost += instance.get_distance(route.path[i], route.path[i + 1]);
        }
        assert!(
            (route.cost - recomputed_cost).abs() <= 1e-6,
            "Vehicle {} cost mismatch: stored {}, recomputed {}",
            route.vehicle_id,
            route.cost,
            recomputed_cost
        );
        assert!(
            recomputed_cost <= v.budget + 1e-6,
            "Vehicle {} exceeded budget: {} > {}",
            route.vehicle_id,
            recomputed_cost,
            v.budget
        );
        recomputed_total_cost += recomputed_cost;

        for &node_id in &route.path[1..route.path.len() - 1] {
            assert!(!depots.contains(&node_id), "Depot node {} appeared as intermediate stop", node_id);
            *client_counts.entry(node_id).or_insert(0) += 1;
        }
    }

    assert!(
        (solution.total_cost - recomputed_total_cost).abs() <= 1e-6,
        "Total cost mismatch: stored {}, recomputed {}",
        solution.total_cost,
        recomputed_total_cost
    );

    for (&node_id, &count) in &client_counts {
        assert_eq!(
            count, 1,
            "Client node {} visited {} times across routes: {:?}",
            node_id,
            count,
            solution.routes.iter().map(|r| &r.path).collect::<Vec<_>>()
        );
    }

    let visited_clients: HashSet<usize> = client_counts.keys().copied().collect();

    fn exists_valid_selection(
        instance: &tcops::common::instance::Instance,
        depots: &HashSet<usize>,
        visited_clients: &HashSet<usize>,
        sg_idx: usize,
        used_clusters: &mut HashSet<usize>,
        covered_clients: &mut HashMap<usize, usize>,
        current_score: f64,
        target_score: f64,
    ) -> bool {
        if sg_idx == instance.subgroups.len() {
            return (current_score - target_score).abs() <= 1e-6
                && visited_clients
                    .iter()
                    .all(|n| covered_clients.get(n).copied().unwrap_or(0) > 0);
        }

        if exists_valid_selection(
            instance,
            depots,
            visited_clients,
            sg_idx + 1,
            used_clusters,
            covered_clients,
            current_score,
            target_score,
        ) {
            return true;
        }

        let sg = &instance.subgroups[sg_idx];
        let can_select_clusters = sg
            .parent_cluster_ids
            .iter()
            .all(|c_id| !used_clusters.contains(c_id));
        let all_nodes_available = sg
            .node_ids
            .iter()
            .all(|n| depots.contains(n) || visited_clients.contains(n));

        if can_select_clusters && all_nodes_available {
            for &c_id in &sg.parent_cluster_ids {
                used_clusters.insert(c_id);
            }
            for &n in &sg.node_ids {
                if !depots.contains(&n) {
                    *covered_clients.entry(n).or_insert(0) += 1;
                }
            }

            let ok = exists_valid_selection(
                instance,
                depots,
                visited_clients,
                sg_idx + 1,
                used_clusters,
                covered_clients,
                current_score + sg.profit,
                target_score,
            );

            for &n in &sg.node_ids {
                if !depots.contains(&n) {
                    let entry = covered_clients.get_mut(&n).unwrap();
                    *entry -= 1;
                    if *entry == 0 {
                        covered_clients.remove(&n);
                    }
                }
            }
            for &c_id in &sg.parent_cluster_ids {
                used_clusters.remove(&c_id);
            }

            if ok {
                return true;
            }
        }

        false
    }

    let mut used_clusters = HashSet::new();
    let mut covered_clients = HashMap::new();
    assert!(
        exists_valid_selection(
            instance,
            &depots,
            &visited_clients,
            0,
            &mut used_clusters,
            &mut covered_clients,
            0.0,
            solution.total_score,
        ),
        "No valid explicit subgroup selection matches total_score={} for routes {:?}",
        solution.total_score,
        solution.routes.iter().map(|r| &r.path).collect::<Vec<_>>()
    );
}

fn create_heuristic_cli(input_path: &str, max_iterations: usize, max_shaking: usize) -> Cli {
    Cli {
        input: PathBuf::from(input_path),
        mode: SolverMode::Heuristic,
        library: None,
        #[cfg(feature = "lib_good_lp")]
        solver: None,
        max_iterations,
        max_shaking_intensity: max_shaking,
        show: false,
        save: false,
        time_limit: None,
        folder_result: "./result".to_string(),
        custom_result_name: None,
        gurobi_params_file: None,
        enable_fractional_cuts: false,
    }
}

fn load_test_instance(content: &str) -> (tcops::common::instance::Instance, NamedTempFile) {
    let mut temp_file = NamedTempFile::new().expect("Failed to create temp file");
    temp_file
        .write_all(content.as_bytes())
        .expect("Failed to write to temp file");
    let instance = load_instance(temp_file.path()).expect("Failed to parse instance");
    (instance, temp_file)
}

/// Baseline standard hierarchy test
#[test]
fn test_heuristic_baseline_single_hierarchy() {
    let content = "NAME: test_heur_baseline
TYPE: TCOPS
COMMENT: Heuristic baseline test
DIMENSION: 3
SUBGROUPS: 3
CLUSTERS: 3
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 0.0 3.0
2 0.0 4.0 0.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 20.0 2
2 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 50.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert_eq!(solution.total_score, 30.0);
    assert!(solution.total_cost <= 50.0);
    assert!(!solution.routes.is_empty());
    assert_eq!(solution.routes[0].path.first(), Some(&0));
    assert_eq!(solution.routes[0].path.last(), Some(&0));
}

/// Node in multiple subgroups (Node 1 in Subgroups 0 and 1)
#[test]
fn test_heuristic_node_in_multiple_subgroups() {
    let content = "NAME: test_heur_node_multi
TYPE: TCOPS
COMMENT: Node in multiple subgroups heuristic test
DIMENSION: 3
SUBGROUPS: 4
CLUSTERS: 4
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 3.0 4.0
2 0.0 10.0 10.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 15.0 1
1 25.0 1
2 0.0 0
3 0.0 2
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
3 3
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 50.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert!(solution.total_score > 0.0);
    assert!(solution.total_cost <= 50.0);
    assert!(solution.routes[0].path.contains(&1));
    assert_valid_solution(&solution);
}

/// Subgroup in multiple clusters (Subgroup 1 in Clusters 0 and 1)
#[test]
fn test_heuristic_subgroup_in_multiple_clusters() {
    let content = "NAME: test_heur_subgroup_multi
TYPE: TCOPS
COMMENT: Subgroup in multiple clusters heuristic test
DIMENSION: 4
SUBGROUPS: 4
CLUSTERS: 3
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 1.0 0.0
2 0.0 0.0 1.0
3 0.0 1.0 1.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 30.0 2
2 20.0 3
3 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0 1
1 1 2
2 3
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 50.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert!(solution.total_score > 0.0);
    assert!(solution.total_cost <= 50.0);
}

/// Combined multi-node and multi-cluster hierarchy
#[test]
fn test_heuristic_combined_multi_hierarchy() {
    let content = "NAME: test_heur_combined
TYPE: TCOPS
COMMENT: Combined hierarchy heuristic test
DIMENSION: 4
SUBGROUPS: 4
CLUSTERS: 3
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 2.0 0.0
2 0.0 0.0 2.0
3 0.0 2.0 2.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 15.0 1
1 25.0 1 2
2 35.0 2 3
3 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0 1
1 1 2
2 3
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 50.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert!(solution.total_score > 0.0);
    assert!(solution.total_cost <= 50.0);
    assert_valid_solution(&solution);
}

/// Tight budget constraint - cannot visit all nodes
#[test]
fn test_heuristic_tight_budget_constraint() {
    let content = "NAME: test_heur_tight_budget
TYPE: TCOPS
COMMENT: Tight budget constraint test
DIMENSION: 4
SUBGROUPS: 4
CLUSTERS: 4
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 1.0 0.0
2 0.0 10.0 0.0
3 0.0 20.0 0.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 5.0 1
1 15.0 2
2 25.0 3
3 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
3 3
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 5.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 10, 2);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert!(solution.total_cost <= 5.0);
    assert_eq!(solution.total_score, 5.0);
    assert!(solution.routes[0].path.contains(&1));
    assert!(!solution.routes[0].path.contains(&2));
    assert!(!solution.routes[0].path.contains(&3));
}

/// Multi-vehicle distribution
#[test]
fn test_heuristic_multi_vehicle_distribution() {
    let content = "NAME: test_heur_multi_vehicle
TYPE: TCOPS
COMMENT: Multi vehicle test
DIMENSION: 3
SUBGROUPS: 3
CLUSTERS: 3
VEHICLES: 2
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 0.0 3.0
2 0.0 4.0 0.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 20.0 2
2 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 10.0 0 0
1 10.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 15, 3);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert_eq!(solution.routes.len(), 2);
    assert_eq!(solution.total_score, 30.0);
}

/// Zero budget vehicle
#[test]
fn test_heuristic_zero_budget_vehicle() {
    let content = "NAME: test_heur_zero_budget
TYPE: TCOPS
COMMENT: Zero budget vehicle test
DIMENSION: 2
SUBGROUPS: 2
CLUSTERS: 2
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id profit x y
0 0.0 0.0 0.0
1 0.0 1.0 1.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 0.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 5, 1);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.total_score, 0.0);
    assert_eq!(solution.total_cost, 0.0);
}

/// Heuristic solver test where origin (start_node_id) and destination (end_node_id) are different
#[test]
fn test_heuristic_different_origin_destination_single_vehicle() {
    let content = "NAME: test_heur_diff_origin_dest
TYPE: TCOPS
COMMENT: Heuristic distinct origin and destination test
DIMENSION: 4
SUBGROUPS: 4
CLUSTERS: 4
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id x y
0 0.0 0.0
1 0.0 3.0
2 4.0 0.0
3 4.0 3.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 20.0 2
2 0.0 0
3 0.0 3
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
3 3
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 50.0 0 3
";

    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed for different origin and destination");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert!(!solution.routes.is_empty());

    let route = &solution.routes[0];
    assert_eq!(route.path.first(), Some(&0), "Route must start at origin (0)");
    assert_eq!(route.path.last(), Some(&3), "Route must end at destination (3)");
    assert!(route.path.first() != route.path.last(), "Origin and destination must be different");
    assert_eq!(solution.total_score, 30.0);
}

/// Heuristic solver test with multi-vehicle where each vehicle has different origin and destination
#[test]
fn test_heuristic_different_origin_destination_multi_vehicle() {
    let content = "NAME: test_heur_multi_diff_origin_dest
TYPE: TCOPS
COMMENT: Heuristic multi vehicle distinct origin and destination test
DIMENSION: 6
SUBGROUPS: 6
CLUSTERS: 6
VEHICLES: 2
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id x y
0 0.0 0.0
1 0.0 3.0
2 4.0 3.0
3 10.0 0.0
4 10.0 3.0
5 14.0 3.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 20.0 4
2 0.0 0
3 0.0 2
4 0.0 3
5 0.0 5
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
3 3
4 4
5 5
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 10.0 0 2
1 10.0 3 5
";

    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed for multi-vehicle distinct endpoints");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert_eq!(solution.routes.len(), 2);

    let route0 = &solution.routes[0];
    assert_eq!(route0.path.first(), Some(&0), "Vehicle 0 route must start at 0");
    assert_eq!(route0.path.last(), Some(&2), "Vehicle 0 route must end at 2");

    let route1 = &solution.routes[1];
    assert_eq!(route1.path.first(), Some(&3), "Vehicle 1 route must start at 3");
    assert_eq!(route1.path.last(), Some(&5), "Vehicle 1 route must end at 5");

    assert_eq!(solution.total_score, 30.0);
}

/// Heuristic test for multi-vehicle instance where vehicles have distinct origins and destinations,
/// and Vehicle 0 is used while Vehicle 1 remains unused.
#[test]
fn test_heuristic_multi_vehicle_one_used_one_unused_different_endpoints() {
    let content = "NAME: test_heur_multi_used_unused
TYPE: TCOPS
COMMENT: Heuristic multi vehicle one used one unused distinct endpoints
DIMENSION: 6
SUBGROUPS: 6
CLUSTERS: 6
VEHICLES: 2
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id x y
0 0.0 0.0
1 0.0 3.0
2 4.0 3.0
3 10.0 0.0
4 10.0 3.0
5 14.0 3.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 10.0 1
1 0.0 0
2 0.0 2
3 0.0 3
4 0.0 4
5 0.0 5
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
3 3
4 4
5 5
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 20.0 0 2
1 20.0 3 5
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert_eq!(solution.routes.len(), 2);

    // Vehicle 0 is used: visits Node 1
    let route0 = &solution.routes[0];
    assert_eq!(route0.path.first(), Some(&0), "Vehicle 0 starts at 0");
    assert!(route0.path.contains(&1), "Vehicle 0 visits node 1");
    assert_eq!(route0.path.last(), Some(&2), "Vehicle 0 ends at 2");

    // Vehicle 1 is unused: route path is truncated to [3] with cost 0.0
    let route1 = &solution.routes[1];
    assert_eq!(route1.path.first(), Some(&3), "Vehicle 1 starts at 3");
    assert_eq!(route1.path, vec![3], "Unused Vehicle 1 path should be [3]");

    assert_eq!(solution.total_score, 10.0);
}

/// Shared node with zero extra insertion cost (A={1,2} in Cluster 0, B={1} in Cluster 1)
#[test]
fn test_heuristic_shared_node_zero_extra_cost() {
    let content = "NAME: test_heur_shared_zero_cost
TYPE: TCOPS
COMMENT: Shared node with zero extra cost test
DIMENSION: 3
SUBGROUPS: 3
CLUSTERS: 3
VEHICLES: 1
EDGE_WEIGHT_TYPE: EUC_2D
NODE_COORD_SECTION: id x y
0 0.0 0.0
1 0.0 3.0
2 4.0 0.0
SUBGROUP_SECTION: subgroup_id profit id-vertex-list
0 30.0 1 2
1 15.0 1
2 0.0 0
CLUSTER_SECTION: cluster_id id-subgroup-list
0 0
1 1
2 2
VEHICLES_SECTION: id tmax start_node_id end_node_id
0 12.0 0 0
";
    let (instance, temp_file) = load_test_instance(content);
    let cli = create_heuristic_cli(temp_file.path().to_str().unwrap(), 20, 5);

    let solution = solve(&instance, &cli).expect("Heuristic solve should succeed");

    assert_eq!(solution.status, SolutionStatus::Feasible);
    assert_valid_solution(&solution);
    assert_eq!(solution.total_score, 45.0);
    let node1_visits: usize = solution
        .routes
        .iter()
        .flat_map(|r| r.path.iter())
        .filter(|&&n| n == 1)
        .count();
    assert_eq!(node1_visits, 1);
}





