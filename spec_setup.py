from seabreeze.spectrometers import Spectrometer
spec = Spectrometer.from_first_available()
spec
spec.model
spec.serial_number
spec.integration_time_micros(100000)
spec.wavelengths()
spec.intensities()
spec.close()