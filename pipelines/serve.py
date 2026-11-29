"""Publie les 3 flows dans Prefect, avec leur planification, et les execute.

Prerequis (dans un autre terminal) :
    prefect server start            -> interface sur http://127.0.0.1:4200

Puis, depuis la racine du projet :
    python -m pipelines.serve

Ce processus reste ouvert : il lance les flows a l'heure prevue et quand on
clique « Run » dans l'interface. Ctrl + C pour l'arreter.
"""

from datetime import timedelta

from prefect import serve

from pipelines.common import load_params
from pipelines.deploy_flow import deploy_flow
from pipelines.monitoring_flow import monitoring_flow
from pipelines.training_flow import training_flow


def build_deployments():
    minutes = load_params("monitoring").get("interval_minutes", 10)
    monitoring = monitoring_flow.to_deployment(
        name="surveillance-derive",
        interval=timedelta(minutes=minutes),
        description="Sante de l'API + derive Evidently ; declenche le reentrainement.",
        tags=["monitoring"],
    )
    deployment = deploy_flow.to_deployment(
        name="deploiement-modele",
        description="DVC pull, validation, redemarrage, test /predict, rollback.",
        tags=["cd"],
    )
    training = training_flow.to_deployment(
        name="reentrainement",
        cron="0 3 * * 0",  # chaque dimanche a 3 h
        description="Pipeline complet : donnees -> entrainement -> porte qualite.",
        tags=["ct"],
    )
    return monitoring, deployment, training


if __name__ == "__main__":
    serve(*build_deployments())
