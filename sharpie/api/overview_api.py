from django.http import JsonResponse
from sharpie.webserver.data.models import Experiment
from django.views.decorators.http import require_GET

def fields_for(instance):
    """Return all concrete model fields; foreign keys appear as *_id."""
    return {
        field.attname: getattr(instance, field.attname)
        for field in instance._meta.concrete_fields
    }

@require_GET
def overview_api(request):
    experiments = Experiment.objects.prefetch_related(
        "agents",
        "sessions__participants",
        "sessions__episodes__records",
    )

    result = []

    for experiment in experiments:
        experiment_data = fields_for(experiment)
        experiment_data["agent_ids"] = [
            agent.pk for agent in experiment.agents.all()
        ]
        experiment_data["sessions"] = []

        for session in experiment.sessions.all():
            session_data = fields_for(session)
            session_data["participant_ids"] = [
                participant.pk for participant in session.participants.all()
            ]
            session_data["episodes"] = []

            for episode in session.episodes.all():
                episode_data = fields_for(episode)
                episode_data["records"] = [
                    fields_for(record)
                    for record in episode.records.all()
                ]
                session_data["episodes"].append(episode_data)

            experiment_data["sessions"].append(session_data)

        result.append(experiment_data)

    return JsonResponse(result, safe=False)
