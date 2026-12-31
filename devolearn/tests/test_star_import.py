def test_star_import():
    namespace = {}
    exec("from devolearn import *", namespace)
    for name in (
        "lineage_population_model",
        "embryo_generator_model",
        "cell_membrane_segmentor",
        "cell_nucleus_segmentor",
    ):
        assert isinstance(namespace[name], type), name
