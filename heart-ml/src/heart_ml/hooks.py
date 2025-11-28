from kedro.framework.hooks import hook_impl
import logging

logger = logging.getLogger(__name__)


class SparkHooks:
    @hook_impl
    def after_context_created(self, context) -> None:
        """Initialises a SparkSession using the config
        defined in project's conf folder.

        Solo se inicializa si el archivo spark.yaml existe.
        """
        try:
            from pyspark import SparkConf
            from pyspark.sql import SparkSession
        except ImportError:
            # Si PySpark no está disponible, no inicializar Spark
            logger.info("PySpark no está instalado. Continuando sin Spark...")
            return

        # Intentar cargar la configuración de spark
        try:
            parameters = context.config_loader["spark"]
        except Exception as e:
            # Si no existe spark.yaml o hay error, no inicializar Spark
            logger.info("Spark no será inicializado (spark.yaml no encontrado o pipelines no requieren Spark)")
            return

        # Load the spark configuration in spark.yaml using the config loader
        spark_conf = SparkConf().setAll(parameters.items())

        # Initialise the spark session
        try:
            spark_session_conf = (
                SparkSession.builder.appName(context.project_path.name)
                .enableHiveSupport()
                .config(conf=spark_conf)
            )
            _spark_session = spark_session_conf.getOrCreate()
            _spark_session.sparkContext.setLogLevel("WARN")
            logger.info("Sesión de Spark inicializada correctamente")
        except Exception as e:
            logger.warning(f"No se pudo inicializar Spark: {e}. Continuando sin Spark...")
