from .ablation import prepare_task, normalized_views, make_graph, uncertainty, complete


def predict_scores(config, training, labels, query, fraction, seed):
    task = prepare_task(config, training, labels, query, fraction, seed)
    fraction_key = f'{fraction:.2f}'
    cognitive = config['cognitive_adaptation']
    graph = cognitive['recurrent_completion']
    gate = cognitive['uncertainty_gate']
    exponent = cognitive['noise_normalization']['exponent_by_fraction'][fraction_key]
    neighbors = graph['neighbors_by_fraction'][fraction_key]
    iterations = graph['iterations_by_fraction'][fraction_key]
    disagreement_weight = gate['disagreement_weight_by_fraction'][fraction_key]
    views = normalized_views(task, exponent)
    affinity = make_graph(views, neighbors, graph['graph_temperature'], 'geometric')
    return complete(task['accumulated'], affinity, task['class_prior'], iterations,
        recurrence_signal=uncertainty(task, disagreement_weight),
        minimum_recurrence=gate['minimum_recurrence'],
        maximum_recurrence=gate['maximum_recurrence'],
        uncertainty_power=gate['uncertainty_power'])
