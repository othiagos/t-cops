use grb::prelude::*;
use crate::solvers::stop::cluster::StopData;
use crate::solvers::stop::exact::variable::DecisionVariables;

pub fn set_objective(
    model: &mut Model,
    variables: &DecisionVariables,
    data: &StopData,
) -> grb::Result<()> {
    let obj_expr: grb::Expr = data
        .clusters
        .iter()
        .enumerate()
        .filter(|(_, cluster)| cluster.max_profit > 0.0)
        .map(|(k, cluster)| cluster.max_profit * variables.z[k])
        .sum();

    model.set_objective(obj_expr, Maximize)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::instance::{Cluster, Instance, Node, Subgroup, Vehicle};
    use crate::solvers::stop::exact::variable::initialize_variables;

    #[test]
    fn test_set_objective() -> grb::Result<()> {
        let env = Env::new("gurobi.log")?;
        let mut model = Model::with_env("test_stop_obj", &env)?;
        let instance = Instance {
            nodes: vec![
                Node { id: 0, ..Default::default() },
                Node { id: 1, ..Default::default() },
            ],
            subgroups: vec![
                Subgroup { id: 0, profit: 0.0, node_ids: vec![0], ..Default::default() },
                Subgroup { id: 1, profit: 50.0, node_ids: vec![1], ..Default::default() },
            ],
            clusters: vec![
                Cluster { id: 0, subgroup_ids: vec![0] },
                Cluster { id: 1, subgroup_ids: vec![1] },
            ],
            vehicles: vec![
                Vehicle { id: 0, budget: 10.0, start_node_id: 0, end_node_id: 0 },
            ],
            ..Default::default()
        };
        let data = StopData::new(&instance);
        let vars = initialize_variables(&mut model, &instance, &data)?;

        set_objective(&mut model, &vars, &data)?;
        model.update()?;

        assert!(matches!(model.get_attr(attr::ModelSense)?, ModelSense::Maximize));
        Ok(())
    }

    #[test]
    fn test_set_objective_uses_cluster_z_variables() -> grb::Result<()> {
        let env = Env::new("gurobi.log")?;
        let mut model = Model::with_env("test_stop_obj_z", &env)?;
        let instance = Instance {
            nodes: vec![
                Node { id: 0, ..Default::default() },
                Node { id: 1, ..Default::default() },
                Node { id: 2, ..Default::default() },
            ],
            subgroups: vec![
                Subgroup { id: 0, profit: 0.0, node_ids: vec![0], ..Default::default() },
                Subgroup { id: 1, profit: 50.0, node_ids: vec![1], ..Default::default() },
                Subgroup { id: 2, profit: 50.0, node_ids: vec![2], ..Default::default() },
            ],
            clusters: vec![
                Cluster { id: 0, subgroup_ids: vec![0] },
                Cluster { id: 1, subgroup_ids: vec![1, 2] },
            ],
            vehicles: vec![
                Vehicle { id: 0, budget: 10.0, start_node_id: 0, end_node_id: 0 },
            ],
            ..Default::default()
        };
        let data = StopData::new(&instance);
        let vars = initialize_variables(&mut model, &instance, &data)?;

        set_objective(&mut model, &vars, &data)?;
        model.update()?;

        let z0_obj = model.get_obj_attr(attr::Obj, &vars.z[0])?;
        assert!((z0_obj - 50.0).abs() < 1e-6, "Expected z[0] Obj == 50.0, got {}", z0_obj);

        for i in 0..instance.nodes.len() {
            for j in 0..instance.nodes.len() {
                if i != j {
                    let x_obj = model.get_obj_attr(attr::Obj, &vars.x[0][i][j])?;
                    assert!(
                        x_obj.abs() < 1e-6,
                        "Expected x[0][{}][{}] Obj == 0.0, got {}",
                        i,
                        j,
                        x_obj
                    );
                }
            }
        }

        Ok(())
    }
}
